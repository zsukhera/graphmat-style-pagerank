# DRAFT — NOT FOR SUBMISSION

This is a first draft. Sources and claims are registered but not yet verified by a human author. Remove this banner only after every local validator passes and the accountable human authors approve the final document.

# What a graph framework costs on a simple kernel: a from-scratch parallel PageRank measured against GraphMat

Muhammad Mehdi (23i0048), Zain Sukhera (23i0750), Zaid Bin Umer (23i0671). PDC G Section, Section B, Parallel and Distributed Computing (CS-3006). [claim:C001] [evidence:E044]

## Abstract

GraphMat compiles vertex programs into a generalized sparse matrix-vector multiply (SpMV) and is reported to run within about 1.2× of hand-written code [@E001]. We test that claim on the simplest workload it supports. We wrote PageRank from the paper's description in C++ with OpenMP, in six variants that each add one optimization, and measured them against GraphMat's own code on three machines: a 20-core Intel Core i7-14700 (up to 16 threads) and two 2-core cloud machines (AMD EPYC 9V74 and Intel Xeon Platinum 8370C). We first show that GraphMat computes the same ranks as our code except for one rule of its runtime, which never updates a vertex without in-edges; a simulation of that rule reproduces the measured rank differences on six graphs. At equal thread counts our fastest variant is 2.2 to 15.3× faster than GraphMat, and our plain serial loop is 2.5 to 6.1× faster than single-threaded GraphMat. Hardware counters on soc-LiveJournal1 locate the gap: GraphMat executes about 81 instructions per edge against 7 for our CSR loop, yet loses about a ninth as many cycles to L3 misses, so it scales better (9.6× against our 6.6× at 16 threads). Among our variants, dynamic scheduling over many small row blocks gives the largest gain, up to 2.13× over static scheduling. An AVX2 gather kernel on a sliced ELLPACK layout halves the instruction count but gains at most 10% at one thread and loses up to 3× on the Xeon, because the kernel waits on memory. On the lab machine we repeated the comparison for breadth-first search (BFS) and single-source shortest paths (SSSP): every BFS variant is 1.6 to 8.5× faster than GraphMat's BFS, while in SSSP on soc-LiveJournal1 GraphMat overtakes our statically scheduled variants and only the dynamically scheduled ones stay ahead, by 1.21 to 1.82×. [claim:C002] [evidence:E031,E032,E033,E034,E035,E036,E045,E046]

Index terms: PageRank, breadth-first search, shortest paths, sparse matrix-vector multiplication, GraphMat, OpenMP, SIMD, SELL-C-σ, load balancing, hardware performance counters, roofline.

## Introduction

Graph frameworks let a programmer state an algorithm as a small function that runs on every vertex, and leave scheduling, storage and parallelism to the runtime. Pregel introduced this vertex-centric style for distributed clusters [@E014], GraphLab extended it with asynchronous execution [@E010], and shared-memory systems such as Ligra [@E015] and Galois [@E012] brought it to single machines. The convenience has a price. Satish et al. compared several frameworks with hand-optimized native code on large graphs and found the frameworks up to an order of magnitude slower [@E002]. McSherry et al. made the same point from the other direction: a single-threaded program outperformed several distributed graph systems that ran on many cores [@E027]. [claim:C003]

GraphMat is a response to that gap [@E001]. It keeps the vertex-program interface but maps each program onto a generalized SpMV, so that the runtime executes a sparse linear algebra kernel instead of per-vertex callbacks scattered over a graph structure. Its authors report that GraphMat is 1.1 to 7× faster than GraphLab, CombBLAS and Galois, scales 13 to 15× on 24 cores, and stays within about 1.2× of native code. They attribute the result to fewer instructions and fewer memory stalls. GraphMat's source code is public [@E008], so these claims can be tested against the code itself. [claim:C004]

This paper asks what a framework of this kind still costs on the simplest algorithm it supports, on processors released a decade after it was written, and where the cost comes from. We re-implemented PageRank as a generalized SpMV from the description in the GraphMat paper, without reading GraphMat's code first, and then ran both on the same graphs with the same damping factor and the same number of iterations. PageRank suits the question because one iteration is a single SpMV over all edges plus three linear passes over the vertices; there is no frontier, no priority order and no convergence trick that a framework could exploit better than plain code. Section 7 repeats the comparison for two algorithms that do have a frontier, breadth-first search and single-source shortest paths. [claim:C005] [evidence:E040]

The paper makes six contributions.

- An equivalence analysis showing that GraphMat's PageRank program computes the same ranks as ours except for one runtime rule, confirmed by a simulation of that rule on six graphs. [claim:C006] [evidence:E035,E036]
- A like-for-like comparison with GraphMat on three machines, at up to 16 threads, in which our code is faster on every graph at every thread count. [claim:C007] [evidence:E031,E033,E034]
- A six-variant ablation that separates the effect of load balancing, the sparse layout and SIMD, each against a control that differs in one respect. [claim:C008] [evidence:E031,E040]
- Hardware-counter evidence that GraphMat is bound by instruction count and our code by memory latency, which explains both the gap and why the two codes scale differently. [claim:C009] [evidence:E032]
- A provisional roofline view of the same measurements, which places every code far below the memory-bandwidth limit of the lab machine. [claim:C010] [evidence:E041]
- A repeat of the comparison for breadth-first search and single-source shortest paths on the lab machine, two algorithms in which GraphMat's tracking of active vertices has work to save. [claim:C065] [evidence:E045,E046]

The results support the GraphMat paper on one of its two explanations and reverse the other. Against hand-written code GraphMat has the higher instruction count by an order of magnitude, but it has far fewer memory stalls than our kernels, and that second property is why it keeps scaling where our variants flatten. [claim:C011] [evidence:E032]

## Background and related work

### PageRank as a generalized SpMV

PageRank assigns each vertex the stationary probability of a random walk that follows an out-edge with probability d and jumps to a uniformly random vertex otherwise [@E007]. With N vertices, one iteration updates every vertex v as x_{t+1}(v) = (1 − d)/N + d Σ_{u→v} x_{t}(u)/outdeg(u) + d s_{t}/N, where s_{t} is the total rank held by vertices without out-edges (dangling vertices), which is shared equally among all vertices. We use d = 0.85. [claim:C012] [evidence:E040]

The sum is row v of the product A^{T}y, where A is the adjacency matrix and y(u) = x(u)/outdeg(u). In GraphMat's vocabulary a vertex program has four parts: SEND_MESSAGE produces y, PROCESS_MESSAGE is the multiply of the SpMV, REDUCE is the add, and APPLY turns the reduced value into the new rank [@E001]. Because every vertex reads the values of its in-neighbours and writes only its own entry, the iteration can be run as a pull over the rows of A^{T} with no write conflicts between threads, which is the pull side of the push and pull choice analysed by Besta et al. [@E026]. [claim:C013]

### GraphMat

GraphMat stores A^{T} in doubly compressed sparse column (DCSC) tiles, a format designed for blocks with many empty columns [@E009]. It keeps the set of active vertices in a bitvector, cuts the matrix into many more partitions than threads, and schedules the partitions dynamically so that a thread that finishes a light partition takes another [@E001]. Its PageRank program computes x = alpha + (1 − alpha) A^{T}D^{−1}x in single precision from an initial value of 0.3, where D is the diagonal matrix of out-degrees [@E008]. [claim:C014]

### Graph frameworks and their cost

GraphMat belongs to a family of systems that express graph algorithms as sparse linear algebra. The Combinatorial BLAS provides distributed sparse matrix primitives for graph computation [@E011], and GraphBLAS standardizes such primitives over user-chosen semirings [@E023], with SuiteSparse:GraphBLAS as a widely used implementation [@E024]. Other systems keep the graph view and change how the computation is scheduled: Ligra switches between sparse and dense traversal of the frontier [@E015], Galois schedules fine-grained tasks with priorities [@E012], and GraphIt separates the algorithm from a schedule that the programmer can tune [@E022]. [claim:C015]

Studies of these systems often use hand-written code as the yardstick. Satish et al. wrote native implementations to bound what frameworks could reach [@E002]; the GAP Benchmark Suite provides reference implementations of six kernels, PageRank among them, for the same purpose [@E016]; and McSherry et al. proposed reporting the configuration at which a parallel system first outperforms a single thread [@E027]. Our study follows that practice for one framework and one kernel, and adds hardware counters to explain the difference it finds. [claim:C016]

### SpMV formats, memory behaviour and locality

SpMV on multicore processors has long been known to be limited by the memory system more than by arithmetic. Williams et al. tuned SpMV across multicore platforms and found memory bandwidth to be the main constraint [@E013]. The roofline model makes that kind of limit visible by plotting achieved performance against arithmetic intensity under two ceilings, peak compute and memory bandwidth [@E017]; the bandwidth ceiling is commonly measured with the STREAM benchmark [@E028]. [claim:C017]

A CSR row sum is a sequential floating-point reduction over a short row, which a compiler may not reorder and therefore does not vectorize. ELLPACK-style formats assign different rows to different SIMD lanes and pad the rows to equal length. SELL-C-σ limits the padding: rows are sorted by length inside windows of σ rows, grouped into chunks of C rows, and each chunk is padded only to its own longest row [@E003]. [claim:C018]

For PageRank on graphs the difficulty is the irregular read of the contribution vector. Several lines of work attack it directly. Propagation blocking bins the contributions by destination range so that each bin fits in cache [@E018]. Cagra segments the CSR so that the randomly accessed data of each segment fits in the last-level cache [@E021]. Vertex reordering gives neighbouring vertices nearby ids [@E019], although its benefit depends on the structure of the graph [@E020]. We did not implement any of these; our counters indicate that they address the bottleneck our variants share, and we return to them in the discussion. [claim:C019]

## Implementation

### Data layout and the iteration

Our loader reads an edge list, removes duplicate edges and keeps self-loops, as the DiGraph class of NetworkX does [@E006], and builds the CSR of A^{T} with 4-byte column indices: row v lists the in-neighbours of v. Ranks are stored in double precision. An iteration consists of four parallel loops and one scalar step. [claim:C020] [evidence:E040]

```
repeat until diff < eps, or for a fixed count:
  (a) s = sum of x[u] over u with outdeg[u] = 0
  (b) c[u] = x[u] / outdeg[u], or 0 if outdeg[u] = 0
  (c) base = (1 - d) / N + d * s / N
  (d) xnew[v] = base + d * sum of c[u] over u -> v
  (e) diff = sum of |xnew[v] - x[v]| over v
  swap x and xnew
```

Loop (b) is the SEND_MESSAGE step and loop (d) is the SpMV. Loops (a), (b) and (e) do the same work for every vertex and always use OpenMP's static schedule [@E025]. Only loop (d) does work in proportion to the number of edges, and it is the only loop that the variants change. Each thread writes only the entries of xnew that belong to its own rows, so no variant needs atomic operations or locks. The convergence threshold is 10^{−10} with a limit of 1,000 iterations; all benchmarks instead run a fixed 20 iterations so that every code does the same work. [claim:C021] [evidence:E040,E042]

### Six variants

Table 1 lists the variants. Each differs from an earlier one in exactly one respect, so the ratio of two timings isolates one design choice: static against dynamic isolates scheduling on CSR, static against ell_scalar isolates the layout, ell_scalar against simd isolates the vector instructions, and simd against combined isolates scheduling on the sliced layout. [claim:C022] [evidence:E040]

Table 1. The six variants. Each differs from an earlier one in one respect. <!-- [claim:C915] [evidence:E040] -->

| Variant | Layout | SpMV kernel | Schedule of the SpMV | <!-- [claim:C915] [evidence:E040] -->
|---|---|---|---|
| serial | CSR | scalar | one thread, no OpenMP in the loop | <!-- [claim:C915] [evidence:E040] -->
| static | CSR | scalar | static | <!-- [claim:C915] [evidence:E040] -->
| dynamic | CSR | scalar | dynamic, K·T blocks | <!-- [claim:C915] [evidence:E040] -->
| ell_scalar | sliced ELLPACK | scalar | static | <!-- [claim:C915] [evidence:E040] -->
| simd | sliced ELLPACK | AVX2 gather | static | <!-- [claim:C915] [evidence:E040] -->
| combined | sliced ELLPACK | AVX2 gather | dynamic, K·T blocks | <!-- [claim:C915] [evidence:E040] -->

### Dynamic over-partitioning

A static schedule gives each of T threads an equal number of rows. On a graph whose heavy rows are clustered by vertex id, equal rows means unequal edges, and the thread with the most edges sets the time of the loop. The dynamic variants follow GraphMat's remedy: they split the rows into about K·T equal blocks, with a chunk size of ceil(N/(K·T)), and let OpenMP's dynamic schedule hand blocks to whichever thread is free. [claim:C023] [evidence:E040]

We chose K with a sweep at 16 threads on the lab machine (Table 2). On soc-LiveJournal1 the time is flat from K = 16 upward, with 16, 32 and 64 within 3% of each other. On email-Enron K = 32 is the best setting for dynamic and the second best for combined. We use K = 32 everywhere. [claim:C024] [evidence:E037]

Table 2. Choice of K. Median ms per iteration at 16 threads on the lab machine. LJ is soc-LiveJournal1 and Enron is email-Enron. <!-- [claim:C911] [evidence:E037] -->

| K | LJ, dynamic | LJ, combined | Enron, dynamic | Enron, combined | <!-- [claim:C911] [evidence:E037] -->
|---|---:|---:|---:|---:|
| 1 | 34.30 | 33.53 | 0.156 | 0.811 | <!-- [claim:C911] [evidence:E037] -->
| 2 | 24.90 | 26.41 | 0.125 | 0.755 | <!-- [claim:C911] [evidence:E037] -->
| 4 | 20.60 | 21.95 | 0.094 | 0.614 | <!-- [claim:C911] [evidence:E037] -->
| 8 | 21.49 | 19.32 | 0.095 | 0.248 | <!-- [claim:C911] [evidence:E037] -->
| 16 | 18.13 | 17.86 | 0.103 | 0.178 | <!-- [claim:C911] [evidence:E037] -->
| 32 (chosen) | 18.03 | 17.68 | 0.084 | 0.138 | <!-- [claim:C911] [evidence:E037] -->
| 64 | 17.65 | 17.59 | 0.087 | 0.112 | <!-- [claim:C911] [evidence:E037] -->

### Sliced ELLPACK and the AVX2 kernel

The SIMD variants store A^{T} as SELL-4-σ: chunks of four rows, one per lane of a 256-bit register of doubles. A plain ELLPACK layout is out of reach on power-law graphs. On rmat-20, padding every row to the longest one (39,547 entries) would take 154.5 GiB for the 4-byte column indices alone. Sorting rows by length within windows of σ rows before cutting them into chunks removes almost all of the padding (Table 3). With σ = 16,384 the layout stores between 1.005 and 1.074 slots per edge on our graphs. A full sort would pad slightly less, but it would place every heavy row in the first chunks, so that an equal split of chunks between threads would no longer resemble the equal split of rows in the CSR static variant. [claim:C025] [evidence:E037,E040]

Table 3. Stored slots divided by edges for SELL-4-σ, by sorting window σ. <!-- [claim:C912] [evidence:E037] -->

| σ | email-Enron | rmat-20 | soc-LiveJournal1 | <!-- [claim:C912] [evidence:E037] -->
|---|---:|---:|---:|
| 4 (no sorting) | 2.180 | 3.597 | 2.005 | <!-- [claim:C912] [evidence:E037] -->
| 1,024 | 1.036 | 1.384 | 1.031 | <!-- [claim:C912] [evidence:E037] -->
| 4,096 | 1.018 | 1.178 | 1.013 | <!-- [claim:C912] [evidence:E037] -->
| 16,384 (chosen) | 1.007 | 1.074 | 1.005 | <!-- [claim:C912] [evidence:E037] -->
| 65,536 | 1.006 | 1.032 | 1.002 | <!-- [claim:C912] [evidence:E037] -->
| N (full sort) | 1.006 | 1.007 | 1.000 | <!-- [claim:C912] [evidence:E037] -->

For each chunk the kernel loads four column indices, fetches the four contribution values with one `vgatherdpd` instruction, and adds them to a four-lane accumulator. Padding slots hold the index N, and the contribution vector has one extra element that is always zero, so the kernel needs no masks and no bounds checks. Entries of a row keep their CSR order, so every row is summed in the same order as in the serial code. A permutation array maps each lane back to the vertex whose rank it computed. We wrote the kernel with intrinsics because `#pragma omp simd` produced no gather in the three forms we tried with GCC 16.2. The ell_scalar variant walks the same layout with scalar code and is the control for the vector instructions. [claim:C026] [evidence:E040]

### Correctness

Every variant is checked against NetworkX's pagerank function [@E006] and against our serial result, with an L1 tolerance of 10^{−6}. All 147 checks pass on the lab machine, at 1, 3 and 16 threads, and all 98 pass on each cloud machine, at 1 and 4 threads. On soc-LiveJournal1 every parallel variant is within an L1 distance of 6.6 × 10^{−15} of the serial result. [claim:C027] [evidence:E037,E038]

## The GraphMat baseline

### Running GraphMat like for like

We build GraphMat at commit a892c36 with its own g++ flags and run its PageRank and Degree vertex programs, copied unchanged, through its runtime [@E008]. A short driver fixes four settings so that GraphMat does the same work as our variants: it loads the same deduplicated edges through our loader, sets alpha = 1 − d so that the damping is the same, runs exactly 20 iterations in place of GraphMat's convergence test, and times the iteration loop only. On every run the driver also checks that GraphMat's Degree program finds the same out-degree for every vertex as our loader. [claim:C028] [evidence:E040]

### Relating GraphMat's ranks to ours

GraphMat's program differs from ours in precision, initial value and the handling of dangling vertices, so the two codes cannot be compared entry by entry without some analysis. At a fixed point, our update gives x = c(I − dA^{T}D^{−1})^{−1}1 for a scalar c that absorbs the dangling term, and GraphMat's update gives the same vector scaled by alpha. After normalization the two rank vectors should therefore be equal. [claim:C029] [evidence:E040]

They are equal on email-Enron, where the L1 distance after 100 iterations is 8 × 10^{−7}, the size expected from single-precision rounding. They are not equal on the other graphs (Table 4). The cause is one rule of GraphMat's runtime: APPLY runs only on vertices that receive a message. A vertex without in-edges never receives one, so it keeps its initial value of 0.3 where the formula would give it alpha, and it passes that larger value on to its neighbours. email-Enron has no such vertex; rmat-20 has 501,411 and soc-LiveJournal1 has 358,331. [claim:C030] [evidence:E035,E036]

We confirmed this explanation with a NumPy simulation of GraphMat's update. With the rule applied, the simulation reproduces the L1 distance, the Spearman correlation and the top-k overlap of Table 4 on all six graphs. With the rule removed, so that every vertex is updated, the simulated ranks agree with ours to an L1 distance below 10^{−7}. GraphMat therefore performs the same SpMV over the same edges as our code in every iteration, and its time per iteration is a fair baseline even though its final ranks differ. [claim:C031] [evidence:E035,E036]

Table 4. GraphMat's ranks against ours after 100 iterations. Top-k is top-100 except on the test graphs (*), where it is limited by the vertex count. <!-- [claim:C910] [evidence:E035,E036] -->

| Graph | Vertices without in-edges | L1 distance | Spearman ρ | Top-k shared | <!-- [claim:C910] [evidence:E035,E036] -->
|---|---:|---:|---:|---:|
| tiny* | 1 of 6 | 5.375e-02 | 0.7714 | 6 of 6 | <!-- [claim:C910] [evidence:E035,E036] -->
| edge_cases* | 3 of 10 | 2.262e-01 | 0.8113 | 10 of 10 | <!-- [claim:C910] [evidence:E035,E036] -->
| rmat-10* | 320 of 1,024 | 1.008e-01 | 0.7885 | 99 | <!-- [claim:C910] [evidence:E035,E036] -->
| email-Enron | 0 | 7.96e-07 | 1.0000 | 100 | <!-- [claim:C910] [evidence:E035,E036] -->
| rmat-20 | 501,411 | 1.482e-01 | 0.2845 | 97 | <!-- [claim:C910] [evidence:E035,E036] -->
| soc-LiveJournal1 | 358,331 | 4.569e-02 | 0.9489 | 95 | <!-- [claim:C910] [evidence:E035,E036] -->

## Experimental setup

Table 5 lists the machines. The lab machine is a hybrid processor with eight performance cores and twelve efficiency cores. We bind one thread per core with OMP_PLACES=cores and OMP_PROC_BIND=close, so threads 1 to 8 run on performance cores and threads 9 to 16 on efficiency cores. The two cloud machines are GitHub Actions runners: virtual machines with two cores, four hardware threads and 16 GB of memory, shared with other tenants. GraphMat and all six variants ran on all three machines, compiled with -O3 -march=native. [claim:C032] [evidence:E037,E039]

Table 5. Machines. <!-- [claim:C916] [evidence:E037,E039] -->

| Machine | Cores (threads) | L3 | Compiler | Threads run | <!-- [claim:C916] [evidence:E037,E039] -->
|---|---|---|---|---|
| Intel Core i7-14700 (lab) | 8 P + 12 E (28) | 33 MiB | GCC 15.2 | 1, 2, 4, 8, 16 | <!-- [claim:C916] [evidence:E037,E039] -->
| AMD EPYC 9V74 (cloud VM) | 2 (4) | 32 MiB | GCC 13.3 | 1, 2, 4 | <!-- [claim:C916] [evidence:E037,E039] -->
| Intel Xeon Platinum 8370C (cloud VM) | 2 (4) | 48 MiB | GCC 11.4 | 1, 2, 4 | <!-- [claim:C916] [evidence:E037,E039] -->

Table 6 lists the graphs. email-Enron and soc-LiveJournal1 come from the SNAP collection [@E005]. rmat-20 comes from our R-MAT generator [@E004] with the Graph500 parameters, scale 20 and edge factor 16, followed by a random permutation of the vertex ids. Without the permutation the heavy vertices of an R-MAT graph all have small ids, which exaggerates the imbalance of a static schedule far beyond what the real graphs show. [claim:C033] [evidence:E040]

Table 6. Graphs after removing duplicate edges. <!-- [claim:C913] [evidence:E036,E037] -->

| Graph | Vertices | Edges | Max in-degree | No in-edges | Source | <!-- [claim:C913] [evidence:E036,E037] -->
|---|---:|---:|---:|---:|---:|
| email-Enron | 36,692 | 367,662 | 1,383 | 0 | SNAP | <!-- [claim:C913] [evidence:E036,E037] -->
| rmat-20 | 1,048,576 | 16,087,413 | 39,547 | 501,411 | R-MAT, scale 20 | <!-- [claim:C913] [evidence:E036,E037] -->
| soc-LiveJournal1 | 4,847,571 | 68,993,773 | 13,906 | 358,331 | SNAP | <!-- [claim:C913] [evidence:E036,E037] -->

Each timing is the median of 10 runs of 20 fixed iterations and covers the iteration loop only, without loading or building the layout. Hardware counters come from perf stat on the lab machine for soc-LiveJournal1. Because perf counts the whole process, each configuration runs twice, with 10 and with 110 iterations, and we report the difference divided by 100; this cancels the cost of loading the graph and building the layout. The stall-cycle counters exist only on the performance cores, so at 16 threads they cover the first eight threads. [claim:C034] [evidence:E042,E037]

## Results

### Against GraphMat

Our code is faster than GraphMat on all three machines, on every graph and at every thread count (Tables 7, 8 and 9). With one thread our plain serial loop is 2.5 to 3.2× faster than GraphMat on the two large graphs and 5.8 to 6.1× faster on email-Enron. At equal thread counts our fastest variant is 2.2 to 4.3× faster on the large graphs and 6.8 to 15.3× faster on email-Enron. [claim:C035] [evidence:E031,E033,E034]

Table 7. GraphMat against our code, ms per iteration. The ratio in brackets is GraphMat's time divided by ours at the same thread count. T is 16 on the lab machine and 4 on the cloud machines; the variant named is our fastest at T. Enron is email-Enron and LJ is soc-LiveJournal1. <!-- [claim:C902] [evidence:E031,E033,E034] -->

| Machine, T | Graph | GraphMat, 1 | Our serial | GraphMat, T | Our best at T | <!-- [claim:C902] [evidence:E031,E033,E034] -->
|---|---:|---:|---:|---:|---:|
| Lab, 16 | Enron | 1.88 | 0.309 (6.07×) | 0.510 | 0.075 (dynamic, 6.80×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->
| Lab, 16 | rmat-20 | 67.5 | 24.1 (2.80×) | 7.93 | 2.92 (dynamic, 2.72×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->
| Lab, 16 | LJ | 370 | 117 (3.16×) | 38.4 | 17.6 (combined, 2.18×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->
| AMD, 4 | Enron | 2.76 | 0.467 (5.92×) | 1.24 | 0.147 (combined, 8.41×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->
| AMD, 4 | rmat-20 | 101 | 35.2 (2.86×) | 45.3 | 10.5 (ell_scalar, 4.32×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->
| AMD, 4 | LJ | 541 | 219 (2.46×) | 228 | 77.7 (dynamic, 2.94×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->
| Xeon, 4 | Enron | 3.43 | 0.587 (5.84×) | 2.02 | 0.227 (dynamic, 8.89×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->
| Xeon, 4 | rmat-20 | 126 | 47.9 (2.63×) | 62.2 | 27.2 (ell_scalar, 2.29×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->
| Xeon, 4 | LJ | 710 | 227 (3.13×) | 310 | 101 (dynamic, 3.07×) | <!-- [claim:C902] [evidence:E031,E033,E034] -->

Table 8. Lab machine, median ms per iteration by thread count. <!-- [claim:C901] [evidence:E031] -->

| Graph | Code | 1 | 2 | 4 | 8 | 16 | <!-- [claim:C901] [evidence:E031] -->
|---|---:|---:|---:|---:|---:|---:|
| email-Enron | GraphMat | 1.88 | 1.23 | 0.710 | 0.478 | 0.510 | <!-- [claim:C901] [evidence:E031] -->
|  | serial | 0.309 |  |  |  |  | <!-- [claim:C901] [evidence:E031] -->
|  | static | 0.311 | 0.213 | 0.144 | 0.104 | 0.100 | <!-- [claim:C901] [evidence:E031] -->
|  | dynamic | 0.334 | 0.184 | 0.104 | 0.066 | 0.075 | <!-- [claim:C901] [evidence:E031] -->
|  | ell_scalar | 0.135 | 0.114 | 0.096 | 0.089 | 0.097 | <!-- [claim:C901] [evidence:E031] -->
|  | simd | 0.123 | 0.107 | 0.087 | 0.081 | 0.092 | <!-- [claim:C901] [evidence:E031] -->
|  | combined | 0.124 | 0.106 | 0.073 | 0.058 | 0.140 | <!-- [claim:C901] [evidence:E031] -->
| rmat-20 | GraphMat | 67.48 | 37.74 | 20.80 | 11.10 | 7.93 | <!-- [claim:C901] [evidence:E031] -->
|  | serial | 24.08 |  |  |  |  | <!-- [claim:C901] [evidence:E031] -->
|  | static | 24.02 | 14.07 | 6.86 | 3.92 | 4.31 | <!-- [claim:C901] [evidence:E031] -->
|  | dynamic | 27.49 | 13.28 | 6.79 | 3.86 | 2.92 | <!-- [claim:C901] [evidence:E031] -->
|  | ell_scalar | 21.98 | 11.51 | 6.04 | 3.48 | 4.54 | <!-- [claim:C901] [evidence:E031] -->
|  | simd | 21.03 | 11.05 | 6.17 | 3.14 | 4.84 | <!-- [claim:C901] [evidence:E031] -->
|  | combined | 23.15 | 10.71 | 6.05 | 3.13 | 3.17 | <!-- [claim:C901] [evidence:E031] -->
| soc-LiveJournal1 | GraphMat | 369.83 | 199.79 | 100.11 | 48.59 | 38.42 | <!-- [claim:C901] [evidence:E031] -->
|  | serial | 116.94 |  |  |  |  | <!-- [claim:C901] [evidence:E031] -->
|  | static | 123.19 | 111.54 | 68.67 | 47.72 | 34.22 | <!-- [claim:C901] [evidence:E031] -->
|  | dynamic | 137.14 | 66.03 | 39.75 | 22.40 | 18.17 | <!-- [claim:C901] [evidence:E031] -->
|  | ell_scalar | 101.96 | 84.08 | 60.44 | 39.49 | 29.58 | <!-- [claim:C901] [evidence:E031] -->
|  | simd | 96.02 | 78.80 | 55.77 | 37.86 | 27.79 | <!-- [claim:C901] [evidence:E031] -->
|  | combined | 97.90 | 53.67 | 29.63 | 18.22 | 17.64 | <!-- [claim:C901] [evidence:E031] -->

Table 9. Cloud machines, GraphMat's time divided by the time of each variant at the same thread count T. Enron is email-Enron and LJ is soc-LiveJournal1. <!-- [claim:C903] [evidence:E033,E034] -->

| Machine | Graph | T | static | dynamic | ell_scalar | simd | combined | <!-- [claim:C903] [evidence:E033,E034] -->
|---|---:|---:|---:|---:|---:|---:|---:|
| AMD | Enron | 1 | 5.78 | 5.87 | 11.61 | 9.43 | 9.73 | <!-- [claim:C903] [evidence:E033,E034] -->
|  |  | 4 | 3.67 | 7.54 | 7.11 | 4.62 | 8.41 | <!-- [claim:C903] [evidence:E033,E034] -->
|  | rmat-20 | 1 | 2.59 | 2.61 | 3.14 | 3.25 | 2.70 | <!-- [claim:C903] [evidence:E033,E034] -->
|  |  | 4 | 3.63 | 3.86 | 4.32 | 3.83 | 3.96 | <!-- [claim:C903] [evidence:E033,E034] -->
|  | LJ | 1 | 2.61 | 2.54 | 2.66 | 2.37 | 2.46 | <!-- [claim:C903] [evidence:E033,E034] -->
|  |  | 4 | 1.54 | 2.94 | 1.68 | 1.61 | 2.53 | <!-- [claim:C903] [evidence:E033,E034] -->
| Xeon | Enron | 1 | 5.90 | 5.90 | 11.82 | 3.79 | 3.79 | <!-- [claim:C903] [evidence:E033,E034] -->
|  |  | 4 | 5.50 | 8.89 | 8.86 | 2.65 | 5.77 | <!-- [claim:C903] [evidence:E033,E034] -->
|  | rmat-20 | 1 | 2.53 | 2.55 | 2.98 | 2.24 | 2.21 | <!-- [claim:C903] [evidence:E033,E034] -->
|  |  | 4 | 2.07 | 2.04 | 2.29 | 2.07 | 2.06 | <!-- [claim:C903] [evidence:E033,E034] -->
|  | LJ | 1 | 3.07 | 3.04 | 3.18 | 2.59 | 2.55 | <!-- [claim:C903] [evidence:E033,E034] -->
|  |  | 4 | 1.64 | 3.07 | 1.64 | 1.44 | 2.29 | <!-- [claim:C903] [evidence:E033,E034] -->

The gap is larger than the factor of about 1.2 that the GraphMat paper reports between GraphMat and native code [@E001]. The counters below trace most of it to instruction count. Two differences in the setup may add to it: we built GraphMat with g++, where its authors used the Intel compiler, and we ran it on processors about a decade newer than the ones it was tuned on. [claim:C036] [evidence:E031,E032]

The size of the gap also depends on the variant. On soc-LiveJournal1 on the lab machine our statically scheduled variants lose almost all of their lead as threads are added: static is 3.0× faster than GraphMat at one thread and 1.02× at eight. The dynamically scheduled variants stay above 2× at every thread count (Figure 1). GraphMat balances load by design, so only our variants that do the same keep their distance from it. [claim:C037] [evidence:E031]

![Figure 1. Speedup over single-threaded GraphMat on soc-LiveJournal1, lab machine. The graphmat line is GraphMat's own scaling.](../../results/machines/lab-i7-14700/speedup-soc-LiveJournal1.png) <!-- [claim:C917] [evidence:E031] -->

### Scaling

GraphMat scales better than our code on the large graphs (Table 10). From 1 to 16 threads on the lab machine it speeds up 8.51× on rmat-20 and 9.63× on soc-LiveJournal1. Our best variants reach 8.25× (dynamic, rmat-20) and 6.63× (combined, soc-LiveJournal1) over our serial code. As a result our lead on soc-LiveJournal1 shrinks from 3.9× at one thread to 2.2× at 16. [claim:C038] [evidence:E031]

Table 10. Lab machine, speedup at 8 and 16 threads. GraphMat is measured against its own one-thread time and our variants against our serial code. Enron is email-Enron and LJ is soc-LiveJournal1. <!-- [claim:C904] [evidence:E031] -->

| Code | Enron, 8 | Enron, 16 | rmat-20, 8 | rmat-20, 16 | LJ, 8 | LJ, 16 | <!-- [claim:C904] [evidence:E031] -->
|---|---:|---:|---:|---:|---:|---:|
| GraphMat | 3.93 | 3.68 | 6.08 | 8.51 | 7.61 | 9.63 | <!-- [claim:C904] [evidence:E031] -->
| static | 2.97 | 3.09 | 6.14 | 5.58 | 2.45 | 3.42 | <!-- [claim:C904] [evidence:E031] -->
| dynamic | 4.68 | 4.12 | 6.23 | 8.25 | 5.22 | 6.44 | <!-- [claim:C904] [evidence:E031] -->
| ell_scalar | 3.47 | 3.19 | 6.92 | 5.31 | 2.96 | 3.95 | <!-- [claim:C904] [evidence:E031] -->
| simd | 3.81 | 3.36 | 7.66 | 4.98 | 3.09 | 4.21 | <!-- [claim:C904] [evidence:E031] -->
| combined | 5.33 | 2.21 | 7.69 | 7.59 | 6.42 | 6.63 | <!-- [claim:C904] [evidence:E031] -->

Two effects in Table 10 come from the machine more than from the code. On rmat-20 every statically scheduled variant is slower at 16 threads than at 8 (Table 8), while dynamic keeps improving (Figure 2). Threads 9 to 16 run on efficiency cores, and a static schedule gives those slower cores the same share of rows as the fast ones. On email-Enron an iteration takes about 0.1 ms, and every code except static is slower at 16 threads than at 8: GraphMat drops from 3.93× to 3.68× and combined from 5.33× to 2.21×. At that size the fixed cost of starting and joining a parallel loop is comparable to the work itself. We did not measure that cost separately, so this explanation is a likely one and has not been tested. [claim:C039] [evidence:E031]

![Figure 2. Speedup over single-threaded GraphMat on rmat-20, lab machine.](../../results/machines/lab-i7-14700/speedup-rmat-20.png) <!-- [claim:C918] [evidence:E031] -->

On the cloud machines four threads means two cores with two hardware threads each. GraphMat's speedup over its own one-thread time at four threads is 2.2 to 2.4× on the AMD machine and 1.7 to 2.3× on the Xeon, so these machines show the ordering of the codes at low thread counts but say little about scaling. [claim:C040] [evidence:E033,E034]

### Load balancing

Dynamic scheduling is the largest gain among our variants on both real graphs and on every machine (Table 11). The gain follows the imbalance of the static schedule (Table 12): with 16 threads the heaviest static block of soc-LiveJournal1 holds 4.1 times the mean number of edges, and that of email-Enron 6.5 times. Dynamic scheduling is up to 2.13× faster than static on soc-LiveJournal1 (lab, 8 threads) and up to 2.05× on email-Enron (AMD, 4 threads). [claim:C041] [evidence:E031,E033,E034,E037]

Table 11. Load balancing: static time divided by dynamic time. <!-- [claim:C905] [evidence:E031,E033,E034] -->

| Machine, threads | email-Enron | rmat-20 | soc-LiveJournal1 | <!-- [claim:C905] [evidence:E031,E033,E034] -->
|---|---:|---:|---:|
| Lab, 2 | 1.16 | 1.06 | 1.69 | <!-- [claim:C905] [evidence:E031,E033,E034] -->
| Lab, 4 | 1.38 | 1.01 | 1.73 | <!-- [claim:C905] [evidence:E031,E033,E034] -->
| Lab, 8 | 1.58 | 1.01 | 2.13 | <!-- [claim:C905] [evidence:E031,E033,E034] -->
| Lab, 16 | 1.33 | 1.48 | 1.88 | <!-- [claim:C905] [evidence:E031,E033,E034] -->
| AMD, 2 | 1.30 | 0.99 | 1.68 | <!-- [claim:C905] [evidence:E031,E033,E034] -->
| AMD, 4 | 2.05 | 1.06 | 1.90 | <!-- [claim:C905] [evidence:E031,E033,E034] -->
| Xeon, 2 | 1.32 | 1.02 | 1.73 | <!-- [claim:C905] [evidence:E031,E033,E034] -->
| Xeon, 4 | 1.62 | 0.98 | 1.87 | <!-- [claim:C905] [evidence:E031,E033,E034] -->

Table 12. Edges in the heaviest static block divided by the mean, by thread count. A value of 1.000 is an even split. <!-- [claim:C906] [evidence:E037] -->

| Graph | 2 | 4 | 8 | 16 | <!-- [claim:C906] [evidence:E037] -->
|---|---:|---:|---:|---:|
| email-Enron | 1.667 | 2.802 | 4.342 | 6.507 | <!-- [claim:C906] [evidence:E037] -->
| rmat-20 | 1.008 | 1.028 | 1.058 | 1.070 | <!-- [claim:C906] [evidence:E037] -->
| soc-LiveJournal1 | 1.692 | 2.516 | 3.317 | 4.094 | <!-- [claim:C906] [evidence:E037] -->

rmat-20 is the control. Its blocks are within 7% of even, and the two schedules stay within 6% of each other from 2 to 8 threads on every machine. At 16 threads on the lab machine dynamic is 1.48× faster, although the imbalance of the graph barely changes between 8 and 16 threads (1.058 to 1.070). We attribute that gap to the mix of core types and not to the graph. Dynamic scheduling therefore corrects two different kinds of imbalance in our runs: uneven work per row block on the real graphs and uneven speed per core on the hybrid processor. [claim:C042] [evidence:E031,E037]

Dynamic scheduling has a cost when there is nothing to balance. With one thread dynamic is 7 to 14% slower than static on the lab machine, and on rmat-20 its gain below 16 threads is at most 6%, which is within the run-to-run spread. [claim:C043] [evidence:E031]

### Layout and SIMD

The sliced ELLPACK layout helps at one thread on every machine and every graph: ell_scalar is faster than static CSR by up to 2.30× on email-Enron on the lab machine (Table 13). On email-Enron the advantage shrinks as threads are added, to 1.03× at 16 threads, and on rmat-20 it is absent at 16 threads (0.95×). On soc-LiveJournal1 it stays between 1.14 and 1.33× at every thread count. [claim:C044] [evidence:E031,E033,E034]

Table 13. Lab machine: the layout alone, the vector instructions alone, and the combined variant against our serial code. <!-- [claim:C907] [evidence:E031] -->

| Graph | Threads | static ÷ ell_scalar | ell_scalar ÷ simd | serial ÷ combined | <!-- [claim:C907] [evidence:E031] -->
|---|---:|---:|---:|---:|
| email-Enron | 1 | 2.30 | 1.10 | 2.49 | <!-- [claim:C907] [evidence:E031] -->
|  | 2 | 1.87 | 1.07 | 2.92 | <!-- [claim:C907] [evidence:E031] -->
|  | 4 | 1.50 | 1.10 | 4.23 | <!-- [claim:C907] [evidence:E031] -->
|  | 8 | 1.17 | 1.10 | 5.33 | <!-- [claim:C907] [evidence:E031] -->
|  | 16 | 1.03 | 1.05 | 2.21 | <!-- [claim:C907] [evidence:E031] -->
| rmat-20 | 1 | 1.09 | 1.05 | 1.04 | <!-- [claim:C907] [evidence:E031] -->
|  | 2 | 1.22 | 1.04 | 2.25 | <!-- [claim:C907] [evidence:E031] -->
|  | 4 | 1.14 | 0.98 | 3.98 | <!-- [claim:C907] [evidence:E031] -->
|  | 8 | 1.13 | 1.11 | 7.69 | <!-- [claim:C907] [evidence:E031] -->
|  | 16 | 0.95 | 0.94 | 7.59 | <!-- [claim:C907] [evidence:E031] -->
| soc-LiveJournal1 | 1 | 1.21 | 1.06 | 1.19 | <!-- [claim:C907] [evidence:E031] -->
|  | 2 | 1.33 | 1.07 | 2.18 | <!-- [claim:C907] [evidence:E031] -->
|  | 4 | 1.14 | 1.08 | 3.95 | <!-- [claim:C907] [evidence:E031] -->
|  | 8 | 1.21 | 1.04 | 6.42 | <!-- [claim:C907] [evidence:E031] -->
|  | 16 | 1.16 | 1.06 | 6.63 | <!-- [claim:C907] [evidence:E031] -->

The AVX2 gather gives much less and its sign depends on the machine (Table 14). On the lab processor simd is 5 to 10% faster than the scalar control at one thread. On the AMD machine it is faster on one graph and slower on two. On the Xeon it is slower on all three graphs, and on email-Enron it runs at about a third of the speed of the scalar control. Both cloud machines report the gather-data-sampling mitigation as not applicable, so that mitigation does not explain the slowdown, and we could not identify its cause on machines where we cannot read hardware counters. [claim:C045] [evidence:E031,E033,E034,E039]

Table 14. The vector instructions alone: ell_scalar time divided by simd time at one thread. Values below 1 mean the AVX2 kernel is slower. <!-- [claim:C908] [evidence:E031,E033,E034] -->

| Machine | email-Enron | rmat-20 | soc-LiveJournal1 | <!-- [claim:C908] [evidence:E031,E033,E034] -->
|---|---:|---:|---:|
| Intel Core i7-14700 | 1.10 | 1.05 | 1.06 | <!-- [claim:C908] [evidence:E031,E033,E034] -->
| AMD EPYC 9V74 | 0.81 | 1.04 | 0.89 | <!-- [claim:C908] [evidence:E031,E033,E034] -->
| Intel Xeon 8370C | 0.32 | 0.75 | 0.81 | <!-- [claim:C908] [evidence:E031,E033,E034] -->

### Hardware counters

Table 15 gives the counters for one iteration on soc-LiveJournal1. The GraphMat paper credits its lead over other frameworks to fewer instructions and fewer stalls [@E001]. Against hand-written code the first of these reverses. GraphMat executes 5.6 billion instructions per iteration with one thread, 11 times as many as our CSR loop and 22 times as many as our SIMD kernel. Per edge that is about 81 instructions against 7 and 4. Its SpMV kernel, as written, tests a bitvector and calls the user's multiply and add through function pointers for every edge [@E008]. The processor executes those instructions at 2.85 per cycle, so GraphMat needs 3.5 times our cycles where the instruction counts alone would suggest 11. [claim:C046] [evidence:E032]

Table 15. Lab machine, soc-LiveJournal1, millions of events per iteration. At 16 threads the two stall columns cover the eight performance cores only. <!-- [claim:C909] [evidence:E032] -->

| Code | Threads | Instr. | Cycles | IPC | Cache misses | Stall cycles | L3-miss stalls | <!-- [claim:C909] [evidence:E032] -->
|---|---:|---:|---:|---:|---:|---:|---:|
| GraphMat | 1 | 5579.7 | 1961.6 | 2.85 | 5.4 | 380.3 | 26.9 | <!-- [claim:C909] [evidence:E032] -->
| static | 1 | 500.3 | 562.4 | 0.89 | 12.0 | 317.6 | 239.7 | <!-- [claim:C909] [evidence:E032] -->
| simd | 1 | 250.0 | 507.8 | 0.49 | 12.2 | 350.9 | 267.7 | <!-- [claim:C909] [evidence:E032] -->
| combined | 1 | 250.0 | 507.5 | 0.49 | 12.3 | 349.2 | 268.8 | <!-- [claim:C909] [evidence:E032] -->
| GraphMat | 16 | 6800.7 | 2571.9 | 2.64 | 21.2 | 488.0 | 94.7 | <!-- [claim:C909] [evidence:E032] -->
| static | 16 | 501.9 | 1015.1 | 0.49 | 11.5 | 470.3 | 428.2 | <!-- [claim:C909] [evidence:E032] -->
| simd | 16 | 251.7 | 1024.8 | 0.25 | 11.8 | 467.5 | 438.1 | <!-- [claim:C909] [evidence:E032] -->
| combined | 16 | 251.8 | 1117.1 | 0.23 | 11.1 | 474.9 | 451.6 | <!-- [claim:C909] [evidence:E032] -->

The second claim holds. With one thread GraphMat loses 27 million cycles per iteration to L3 misses and our variants lose 240 to 269 million, nine to ten times as many. GraphMat cuts the rows into 16 partitions per thread and walks each partition column by column [@E008], so its scattered writes stay within the rows of one partition, which probably keeps them in cache. Our kernels gather from a contribution vector of 37 MiB at scattered positions, and that vector is larger than the 33 MiB L3 cache. [claim:C047] [evidence:E032,E037]

Within our variants the counters explain why SIMD gains so little. The ELLPACK layout and the AVX2 kernel together halve the instruction count, from 500 to 250 million per iteration, yet cycles fall only from 562 to 508 million and instructions per cycle fall from 0.89 to 0.49. The instructions that SIMD removes were already overlapped with waiting on memory. Cache misses are the same for all three of our variants in Table 15, at about 12 million per iteration. [claim:C048] [evidence:E032]

The same counters account for the scaling results. From 1 to 16 threads the instruction count of our variants does not change, but their total cycles grow by 1.8 to 2.2×, and L3-miss stalls make up more than 90% of the stall cycles measured on the performance cores. GraphMat's total cycles grow by 1.3×. Its cache misses do rise at 16 threads, from 5 to 21 million per iteration, and its L3-miss stalls from 27 to 95 million, but both start from a much lower base: with one thread, stall cycles are 19% of GraphMat's cycles and 56 to 69% of ours. A code that is short of instructions to execute gains little from more cores when all cores wait on the same memory, while a code that spends most of its cycles executing instructions keeps scaling. [claim:C049] [evidence:E032]

### A provisional roofline view

To place these measurements against the limits of the machine we computed a roofline for soc-LiveJournal1 on the lab machine (Table 16, Figure 3) [@E017]. One PageRank iteration performs the same floating-point work in every code: one addition per edge and five operations per vertex, or 93.2 million operations. Dividing by the measured time gives the performance, and dividing by the estimated traffic from memory gives the arithmetic intensity. A simple model of our CSR loop puts its intensity between 0.079 and 0.149 operations per byte, depending on whether the gathered contributions hit or miss the cache. [claim:C050] [evidence:E041,E031,E032]

Table 16. Roofline quantities for soc-LiveJournal1 on the lab machine. Traffic from memory is estimated as last-level cache misses times 64 bytes. <!-- [claim:C914] [evidence:E041] -->

| Code | Threads | FLOP/byte | GFLOP/s | DRAM GB/s | Share of 89.6 GB/s | <!-- [claim:C914] [evidence:E041] -->
|---|---:|---:|---:|---:|---:|
| GraphMat | 1 | 0.271 | 0.25 | 0.9 | 1% | <!-- [claim:C914] [evidence:E041] -->
| GraphMat | 16 | 0.069 | 2.43 | 35.3 | 39% | <!-- [claim:C914] [evidence:E041] -->
| static | 1 | 0.121 | 0.76 | 6.2 | 7% | <!-- [claim:C914] [evidence:E041] -->
| static | 16 | 0.127 | 2.72 | 21.5 | 24% | <!-- [claim:C914] [evidence:E041] -->
| simd | 1 | 0.119 | 0.97 | 8.1 | 9% | <!-- [claim:C914] [evidence:E041] -->
| simd | 16 | 0.123 | 3.36 | 27.2 | 30% | <!-- [claim:C914] [evidence:E041] -->
| combined | 1 | 0.118 | 0.95 | 8.1 | 9% | <!-- [claim:C914] [evidence:E041] -->
| combined | 16 | 0.131 | 5.29 | 40.4 | 45% | <!-- [claim:C914] [evidence:E041] -->

![Figure 3. Provisional roofline for soc-LiveJournal1 on the lab machine. The bandwidth roof is the 89.6 GB/s upper bound of dual-channel DDR5-5600, not a measurement.](../../results/machines/lab-i7-14700/roofline-soc-LiveJournal1.png) <!-- [claim:C919] [evidence:E041,E030] -->

All of our variants sit at 0.12 to 0.13 operations per byte. The ridge point, where peak compute would start to limit them, is at 1.0 operations per byte with one thread and 10.7 with 16, so the only relevant ceiling is memory bandwidth. Against a bandwidth roof of 89.6 GB/s our variants use 7 to 9% of it with one thread and 24 to 45% with 16. This is consistent with the counters: the kernels are limited by the latency of individual scattered reads and never reach the rate at which the memory channels saturate. [claim:C051] [evidence:E041]

Three parts of this analysis are provisional and should be replaced by measurements before the result is relied on. The bandwidth roof is the theoretical maximum of the fastest memory the processor supports [@E030]; the speed of the installed memory was not recorded, and the STREAM benchmark [@E028] has not yet been run on the lab machine. The peak-compute roofs are theoretical, from core counts, clock rates and 16 double-precision operations per cycle on a performance core. The traffic estimate counts one 64-byte line per last-level cache miss and so omits lines that the prefetcher brings in before they are missed, which means the true traffic is higher and the true intensity lower than Table 16 shows. [claim:C052] [evidence:E041,E030]

## BFS and SSSP

### Two algorithms with a frontier

PageRank is the workload least suited to the machinery a graph framework carries: every vertex is active in every iteration, so GraphMat's bitvector of active vertices saves nothing. The GraphMat paper also evaluates breadth-first search (BFS) and single-source shortest paths (SSSP) [@E001], and for these GraphMat sends messages only from the vertices that changed in the previous round [@E008]. We put both algorithms through the same pipeline on the lab machine, with GraphMat's own BFS and SSSP programs as the baselines. [claim:C066] [evidence:E049]

### Variants, baselines and measurement

Both algorithms are written as pull sweeps over the CSR of A^{T} on 32-bit integers, repeated until a sweep changes nothing. In a BFS sweep a vertex without a depth takes the next depth if one of its in-neighbours is on the current level, and it stops reading its row at the first such neighbour. An SSSP sweep is one synchronous Bellman-Ford round, dist(v) = min(dist(v), dist(u) + w(u, v)) over the in-neighbours u of v. The graph files hold no weights, so each edge gets an integer weight from 1 to 255 computed from a hash of its two endpoints, and GraphMat is given the same weights. Each algorithm has the six variants of Table 1, with the same layouts and schedules; the SIMD kernels work on four 32-bit lanes. Our variants visit every vertex in every sweep and keep no frontier. [claim:C067] [evidence:E049]

The baselines are GraphMat's BFS and SSSP vertex programs, copied unchanged and run through its runtime by drivers like the one for PageRank [@E008]. A run starts at the vertex with the most out-edges (Table 17). Each timing is the median of 10 whole runs, at 1, 2, 4, 8 and 16 threads with the thread placement of the PageRank runs. Hardware counters are reported per whole run on soc-LiveJournal1: each configuration is measured with 2 and with 12 runs in one process, and we report the difference divided by 10. [claim:C068] [evidence:E045,E046,E047,E049]

Distances are integers, so they are compared exactly and not within a tolerance. The serial code is checked against NetworkX [@E006] on the test graphs and on email-Enron, and every other variant against the serial code at 1, 3 and 16 threads; all 127 checks pass for each algorithm. GraphMat's distances equal ours for every vertex of the three benchmark graphs, and GraphMat takes the same number of sweeps as our code. Only the simd and combined binaries contain gather instructions; for SSSP the compiler's vectorizer is switched off in the other four kernels so that they stay scalar controls. [claim:C069] [evidence:E048,E049]

Table 17. Source vertex, vertices reached and sweeps until nothing changes. GraphMat takes the same number of sweeps as our code. <!-- [claim:C920] [evidence:E048] -->

| Graph | Source vertex | Reached | BFS sweeps | Largest depth | SSSP sweeps | Largest distance | <!-- [claim:C920] [evidence:E048] -->
|---|---:|---:|---:|---:|---:|---:|
| email-Enron | 5,038 | 33,696 | 9 | 8 | 19 | 959 | <!-- [claim:C920] [evidence:E048] -->
| rmat-20 | 897,293 | 546,266 | 6 | 5 | 13 | 679 | <!-- [claim:C920] [evidence:E048] -->
| soc-LiveJournal1 | 10,009 | 4,400,347 | 14 | 13 | 39 | 1,181 | <!-- [claim:C920] [evidence:E048] -->

### BFS

Every BFS variant is faster than GraphMat's BFS on every graph and at every thread count, by 1.6 to 8.5× (Tables 18 and 19). With one thread our serial loop is 2.7 to 4.7× faster than GraphMat. GraphMat's own speedup from 1 to 16 threads is 4.6× on soc-LiveJournal1 and 5.6× on rmat-20, below the 9.6× and 8.5× it reached in PageRank; our fastest variant at 16 threads is 7.4× and 11.1× faster than our serial code on those graphs (Figure 4). [claim:C070] [evidence:E045,E031]

Table 18. BFS and SSSP on the lab machine, ms per whole run. The ratio in brackets is GraphMat's time divided by ours at the same thread count; the variant named is our fastest at 16 threads. Enron is email-Enron and LJ is soc-LiveJournal1. <!-- [claim:C921] [evidence:E045,E046] -->

| Algorithm | Graph | GraphMat, 1 | Our serial | GraphMat, 16 | Our best at 16 | <!-- [claim:C921] [evidence:E045,E046] -->
|---|---|---:|---:|---:|---:|
| BFS | Enron | 3.59 | 0.758 (4.73×) | 1.40 | 0.196 (static, 7.12×) | <!-- [claim:C921] [evidence:E045,E046] -->
| BFS | rmat-20 | 100 | 36.6 (2.74×) | 17.8 | 3.28 (dynamic, 5.43×) | <!-- [claim:C921] [evidence:E045,E046] -->
| BFS | LJ | 931 | 326 (2.85×) | 201 | 43.9 (dynamic, 4.58×) | <!-- [claim:C921] [evidence:E045,E046] -->
| SSSP | Enron | 13.8 | 5.08 (2.72×) | 4.15 | 0.671 (dynamic, 6.18×) | <!-- [claim:C921] [evidence:E045,E046] -->
| SSSP | rmat-20 | 289 | 245 (1.18×) | 43.6 | 39.2 (dynamic, 1.11×) | <!-- [claim:C921] [evidence:E045,E046] -->
| SSSP | LJ | 4236 | 3457 (1.23×) | 653 | 487 (combined, 1.34×) | <!-- [claim:C921] [evidence:E045,E046] -->

![Figure 4. BFS: speedup over single-threaded GraphMat on soc-LiveJournal1, lab machine.](../../results/machines/lab-i7-14700/speedup-bfs-soc-LiveJournal1.png) <!-- [claim:C924] [evidence:E045] -->

On soc-LiveJournal1 dynamic scheduling is 1.26 to 1.73× faster than static from 2 to 16 threads. The sliced ELLPACK layout, which helped PageRank, costs time in BFS on this graph: static CSR is 1.2 to 1.4× faster than ell_scalar at every thread count, and ell_scalar executes 49% more instructions than static (Table 20). A likely reason is the early exit: a CSR row stops at the first in-neighbour on the current level, while a chunk of four rows reads on until all four have found one. We did not measure this separately. On rmat-20 the layout helps instead, by 1.29 to 1.50×. [claim:C071] [evidence:E045,E047]

Table 19. BFS and SSSP on the lab machine: GraphMat's time divided by the time of each variant at the same thread count T. Values below 1 mean GraphMat is faster. Enron is email-Enron and LJ is soc-LiveJournal1. <!-- [claim:C922] [evidence:E045,E046] -->

| Algorithm | Graph | T | static | dynamic | ell_scalar | simd | combined | <!-- [claim:C922] [evidence:E045,E046] -->
|---|---|---:|---:|---:|---:|---:|---:|
| BFS | Enron | 1 | 4.80 | 4.74 | 5.55 | 8.49 | 8.48 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 2 | 4.70 | 5.72 | 5.11 | 7.42 | 5.34 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 4 | 4.86 | 6.33 | 4.11 | 5.66 | 5.00 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 8 | 5.48 | 6.20 | 2.85 | 3.82 | 4.93 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 16 | 7.12 | 5.71 | 4.22 | 4.87 | 4.84 | <!-- [claim:C922] [evidence:E045,E046] -->
|  | rmat-20 | 1 | 2.95 | 2.76 | 4.44 | 4.90 | 5.06 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 2 | 3.23 | 3.42 | 4.15 | 5.71 | 5.26 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 4 | 3.64 | 3.75 | 4.87 | 5.69 | 5.69 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 8 | 4.63 | 4.64 | 5.99 | 7.91 | 5.74 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 16 | 3.27 | 5.43 | 4.31 | 3.74 | 4.78 | <!-- [claim:C922] [evidence:E045,E046] -->
|  | LJ | 1 | 2.82 | 2.82 | 2.29 | 2.39 | 3.01 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 2 | 2.59 | 3.27 | 2.04 | 2.08 | 3.24 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 4 | 2.49 | 3.60 | 1.76 | 1.61 | 3.70 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 8 | 2.50 | 3.99 | 1.88 | 2.16 | 3.40 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 16 | 2.65 | 4.58 | 2.14 | 1.91 | 4.01 | <!-- [claim:C922] [evidence:E045,E046] -->
| SSSP | Enron | 1 | 2.69 | 2.59 | 5.82 | 8.23 | 8.21 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 2 | 2.45 | 3.13 | 4.40 | 6.08 | 7.55 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 4 | 2.27 | 3.76 | 3.28 | 4.37 | 7.40 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 8 | 2.31 | 4.76 | 2.64 | 3.42 | 6.90 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 16 | 3.25 | 6.18 | 3.27 | 4.06 | 3.59 | <!-- [claim:C922] [evidence:E045,E046] -->
|  | rmat-20 | 1 | 1.19 | 1.13 | 1.36 | 1.52 | 1.36 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 2 | 1.13 | 1.16 | 1.41 | 1.69 | 1.72 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 4 | 1.27 | 1.29 | 1.43 | 1.81 | 1.78 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 8 | 1.29 | 1.35 | 1.39 | 1.63 | 1.61 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 16 | 0.83 | 1.11 | 0.72 | 0.71 | 1.06 | <!-- [claim:C922] [evidence:E045,E046] -->
|  | LJ | 1 | 1.22 | 1.21 | 1.33 | 1.64 | 1.64 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 2 | 0.96 | 1.30 | 0.90 | 1.15 | 1.77 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 4 | 0.75 | 1.35 | 0.71 | 0.89 | 1.82 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 8 | 0.66 | 1.28 | 0.60 | 0.73 | 1.48 | <!-- [claim:C922] [evidence:E045,E046] -->
|  |  | 16 | 0.67 | 1.25 | 0.71 | 0.82 | 1.34 | <!-- [claim:C922] [evidence:E045,E046] -->

### SSSP

SSSP is closer. On email-Enron every variant is 2.3 to 8.2× faster than GraphMat. On rmat-20 every variant leads by 1.1 to 1.8× up to 8 threads, and at 16 threads only dynamic (1.11×) and combined (1.06×) still do. On soc-LiveJournal1 every variant leads with one thread, by 1.2 to 1.6×, but static and ell_scalar fall behind GraphMat from 2 threads and simd from 4, as far as 0.60×, while dynamic stays 1.21 to 1.35× ahead and combined 1.34 to 1.82× (Table 19, Figure 5). [claim:C072] [evidence:E046]

![Figure 5. SSSP: speedup over single-threaded GraphMat on soc-LiveJournal1, lab machine. The graphmat line passes every statically scheduled variant.](../../results/machines/lab-i7-14700/speedup-sssp-soc-LiveJournal1.png) <!-- [claim:C925] [evidence:E046] -->

Load balancing decides this result. On soc-LiveJournal1 dynamic is 1.35 to 1.95× faster than static from 2 to 16 threads, and GraphMat, which balances load by design, passes every variant that does not. The vector instructions give more here than in PageRank: with one thread simd is 1.12 to 1.42× faster than ell_scalar in SSSP and 1.04 to 1.53× in BFS, against 1.05 to 1.10× in PageRank on the same machine. [claim:C073] [evidence:E045,E046,E031]

### Hardware counters

Table 20 gives the counters for one whole run on soc-LiveJournal1 with one thread. In BFS GraphMat executes 13.3 billion instructions, 7.8 times as many as our CSR loop, and it also loses more cycles to L3 misses than any of our variants: 773 million against 365 to 541 million. In SSSP GraphMat executes 54.5 billion instructions, only 2.2 times as many as our CSR loop, and loses 1.3 billion cycles to L3 misses against 3.0 to 8.8 billion for our variants. The pattern of PageRank, in which GraphMat executes many more instructions and stalls far less on memory, therefore holds for SSSP with a much smaller instruction gap. It does not hold for BFS, where GraphMat is behind on both counts. [claim:C074] [evidence:E047,E032]

Table 20. Lab machine, soc-LiveJournal1, one thread: millions of events per whole run. <!-- [claim:C923] [evidence:E047] -->

| Algorithm | Code | Instr. | Cycles | IPC | Cache misses | Stall cycles | L3-miss stalls | <!-- [claim:C923] [evidence:E047] -->
|---|---|---:|---:|---:|---:|---:|---:|
| BFS | GraphMat | 13,309 | 5,354 | 2.49 | 72 | 1,752 | 773 | <!-- [claim:C923] [evidence:E047] -->
|  | serial | 1,712 | 1,747 | 0.98 | 28 | 950 | 480 | <!-- [claim:C923] [evidence:E047] -->
|  | static | 1,712 | 1,804 | 0.95 | 29 | 1,006 | 541 | <!-- [claim:C923] [evidence:E047] -->
|  | dynamic | 1,713 | 1,779 | 0.96 | 29 | 977 | 494 | <!-- [claim:C923] [evidence:E047] -->
|  | ell_scalar | 2,549 | 1,984 | 1.28 | 29 | 809 | 365 | <!-- [claim:C923] [evidence:E047] -->
|  | simd | 1,079 | 1,656 | 0.65 | 29 | 966 | 456 | <!-- [claim:C923] [evidence:E047] -->
|  | combined | 1,073 | 1,669 | 0.64 | 29 | 980 | 474 | <!-- [claim:C923] [evidence:E047] -->
| SSSP | GraphMat | 54,544 | 22,628 | 2.41 | 163 | 6,097 | 1,297 | <!-- [claim:C923] [evidence:E047] -->
|  | serial | 24,572 | 23,570 | 1.04 | 427 | 12,602 | 8,754 | <!-- [claim:C923] [evidence:E047] -->
|  | static | 24,389 | 19,161 | 1.27 | 366 | 8,689 | 4,472 | <!-- [claim:C923] [evidence:E047] -->
|  | dynamic | 24,387 | 18,497 | 1.32 | 342 | 7,954 | 3,406 | <!-- [claim:C923] [evidence:E047] -->
|  | ell_scalar | 19,846 | 17,049 | 1.16 | 349 | 7,193 | 2,982 | <!-- [claim:C923] [evidence:E047] -->
|  | simd | 8,009 | 13,511 | 0.59 | 333 | 8,109 | 4,472 | <!-- [claim:C923] [evidence:E047] -->
|  | combined | 7,877 | 13,702 | 0.57 | 337 | 8,303 | 4,719 | <!-- [claim:C923] [evidence:E047] -->

Our SSSP and BFS kernels wait on memory as the PageRank kernels do. The AVX2 kernel removes 60% of the instructions of ell_scalar in SSSP but 21% of its cycles, and 58% of the instructions in BFS but 17% of the cycles. [claim:C075] [evidence:E047]

The spread between runs is larger for BFS than for SSSP. The range between the fastest and slowest of the 10 runs has a median of 9% of the median time for BFS and 3% for SSSP. It is largest on email-Enron, where a whole BFS of our code takes less than a millisecond and the range reaches 268% (simd, 16 threads). On soc-LiveJournal1 the range is at most 25% for BFS and about 10% for SSSP, so on that graph only the ratios close to 1 are within the noise. [claim:C076] [evidence:E045,E046]

## Discussion

### What the comparison shows

A general framework pays for its generality on a simple algorithm. Our serial loop alone is 2.5 to 6.1× faster than single-threaded GraphMat, a larger factor than most of our own optimizations give, and the counters attribute it to the instructions GraphMat spends on each edge. This agrees with the earlier findings that hand-written code sets a bar that frameworks do not reach [@E002] [@E027], and it extends them to one more framework on recent processors. [claim:C053] [evidence:E031,E032,E033,E034]

The same counters show what GraphMat does well. Its partitioned traversal keeps L3-miss stalls at about a ninth of ours, and it keeps scaling where our memory-bound kernels flatten. Whether GraphMat would overtake our variants at higher core counts cannot be read from our data, which stop at 16 threads on a hybrid processor. [claim:C054] [evidence:E031,E032]

BFS and SSSP qualify the first lesson. In BFS the hand-written code keeps a lead of 1.6 to 8.5×. In SSSP on the largest graph that lead survives only with load balancing: GraphMat overtakes every one of our variants that uses a static schedule, and the variants that balance load as GraphMat does stay 1.21 to 1.82× ahead. What a framework costs therefore depends on the algorithm, and for SSSP it also depends on whether the hand-written code does the load balancing that the framework already provides. [claim:C077] [evidence:E045,E046]

For our own variants the ablation gives a clear order of importance. Balancing the load matters most, because it removes waiting that no amount of kernel tuning can recover. The layout matters next, mainly at low thread counts. The vector instructions matter least, because they reduce a quantity, the instruction count, that was not limiting the kernel. A layout and a SIMD kernel deliver fewer instructions; fewer stalls need a better order of memory accesses. [claim:C055] [evidence:E031,E032]

### Limitations

The cloud machines are 2-core virtual machines shared with other tenants. We report medians of 10 runs, and the spread is recorded in the result files: the range between the fastest and slowest run has a median of 9% of the median time on the lab machine, 7% on the AMD machine and 4% on the Xeon. A tenth of the lab configurations have a range above 37%, and the largest is 128% (ell_scalar, rmat-20, 8 threads). Ratios close to 1 in our tables are therefore within noise, and we draw conclusions only from the larger ones. [claim:C056] [evidence:E031,E033,E034]

GraphMat was built with g++ and not with the Intel compiler its authors used, and we did not tune its number of partitions. The lab processor is hybrid, so its 16-thread points mix the effect of graph skew with the effect of two kinds of cores, and its stall counters exist only on the performance cores. Hardware counters were collected on one graph and one machine. PageRank touches every edge in every iteration, which is the case least favourable to the machinery GraphMat carries for algorithms with sparse frontiers. BFS and SSSP exercise that machinery, but we ran them on the lab machine only and from one source vertex per graph. Our variants for them sweep every vertex in every round and keep no frontier, so reference implementations that do keep one, such as those of the GAP Benchmark Suite [@E016], would be a stronger hand-written baseline than ours. [claim:C057] [evidence:E032,E037,E049]

The comparison of ranks rests on a simulation of GraphMat's rule and not on a modified GraphMat. The simulation reproduces the measured differences on six graphs, which we take as strong support for the explanation, but we did not patch GraphMat's runtime to apply the update to every vertex and confirm that the ranks then agree. [claim:C058] [evidence:E035,E036]

### Future work

The counters point to the next step: reduce the L3 misses of the SpMV. Blocking the SpMV by row ranges as GraphMat does, binning contributions by destination as in propagation blocking [@E018], segmenting the CSR to fit the cache [@E021], or renumbering vertices so that neighbours have nearby ids [@E019] would each attack the misses directly. The SIMD kernel should be re-measured after such a change, since its benefit depends on the kernel no longer waiting on memory. Measuring STREAM on the lab machine would turn the roofline into a measured one, and repeating the counters on a processor with identical cores would separate graph skew from core heterogeneity. [claim:C059]

## Conclusion

GraphMat's PageRank computes our PageRank except for one rule of its runtime, and a from-scratch implementation of the same SpMV is 2.2 to 15.3× faster than GraphMat at equal thread counts on three machines, at up to 16 threads. GraphMat spends 11 times as many instructions per iteration as our CSR loop but loses about a ninth as many cycles to L3 misses, so it scales better than our code. Among our optimizations, dynamic scheduling over many small row blocks matters most on real graphs, the sliced ELLPACK layout helps mainly at low thread counts, and the AVX2 gather kernel, although it halves the instruction count, gains about 10% at best and loses on some processors, because our SpMV waits on memory. For BFS and SSSP, measured on the lab machine only, every BFS variant is 1.6 to 8.5× faster than GraphMat's BFS, while in SSSP on soc-LiveJournal1 only the dynamically scheduled variants stay ahead of GraphMat at every thread count, by 1.21 to 1.82×, and the statically scheduled ones fall as far as 0.60×. [claim:C060] [evidence:E031,E032,E033,E034,E035,E036,E045,E046]

## Author contributions

Draft statement, agreed among the authors but not yet recorded as CRediT roles. Muhammad Mehdi: the parallel kernels (dynamic scheduling with over-partitioning, the sliced ELLPACK layout with its scalar control and the AVX2 gather kernel, and the combined variant), the GraphMat driver and the cloud runs. Zain Sukhera: the foundation of the code base, the loader and CSR, the serial and static variants, the correctness tests, the Linux checks and the rank comparison with GraphMat. Zaid Bin Umer: the benchmark and perf scripts, the tools, the lab-machine runs and their analysis, and the earlier report, paper and slides. The BFS and SSSP work was added after that statement and is described here from the commit history, not from an agreement among the authors: Muhammad Mehdi wrote the BFS and SSSP variants, their GraphMat baseline drivers, the distance tests and the run script, and Zain Sukhera ran them on the lab machine. [claim:C061] [evidence:E044]

## Funding

The authors have not yet confirmed a funding statement for this draft.

## Competing interests

The authors have not yet confirmed a competing-interests statement for this draft.

## Ethics and consent

The study uses two public network datasets from the SNAP collection and one synthetic graph [@E005]. The authors collected no data from people. Whether the venue needs a formal ethics statement has not yet been checked. [claim:C064]

## Data and code availability

The source code, benchmark scripts and result files are in the public repository at https://github.com/zsukhera/graphmat-style-pagerank. Timings are under results/machines, one folder per machine. The roofline table and figure are under results/machines/lab-i7-14700 and were produced by tools/roofline.py. The BFS and SSSP timings, counters and check logs are in the same folder, in files whose names contain bfs or sssp. This draft and its evidence registry are under paper/. [claim:C062] [evidence:E040,E044]

## AI-use disclosure

Draft statement, to be confirmed by the authors against the policy of the target venue. The authors used Claude (Anthropic), through Claude Code, as a programming and writing assistant throughout the project. This draft of the paper was written by Claude from the project's result files, using the scientific-writing skill of Scientific Agent Skills [@E029] for the evidence registry and local checks, and following by hand the stages of PaperOrchestra (outline, literature, section writing, refinement) [@E043], whose own pipeline was not run. The authors have not yet verified the text, the claims or the references of this draft. AI is not an author of this work. [claim:C063]

## References

<!-- references:start -->
1. N. Sundaram et al., "GraphMat: High performance graph analytics made productive," Proceedings of the VLDB Endowment 8(11), pp. 1214-1225, 2015. doi:10.14778/2809974.2809983 <!-- [claim:C801] [@E001] -->
2. G. Malewicz et al., "Pregel: A system for large-scale graph processing," Proc. ACM SIGMOD International Conference on Management of Data, pp. 135-146, 2010. doi:10.1145/1807167.1807184 <!-- [claim:C814] [@E014] -->
3. Y. Low, D. Bickson, J. Gonzalez, C. Guestrin, A. Kyrola and J. M. Hellerstein, "Distributed GraphLab: A framework for machine learning and data mining in the cloud," Proceedings of the VLDB Endowment 5(8), pp. 716-727, 2012. doi:10.14778/2212351.2212354 <!-- [claim:C810] [@E010] -->
4. J. Shun and G. E. Blelloch, "Ligra: A lightweight graph processing framework for shared memory," Proc. ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming, pp. 135-146, 2013. doi:10.1145/2442516.2442530 <!-- [claim:C815] [@E015] -->
5. D. Nguyen, A. Lenharth and K. Pingali, "A lightweight infrastructure for graph analytics," Proc. ACM Symposium on Operating Systems Principles, pp. 456-471, 2013. doi:10.1145/2517349.2522739 <!-- [claim:C812] [@E012] -->
6. N. Satish et al., "Navigating the maze of graph analytics frameworks using massive graph datasets," Proc. ACM SIGMOD International Conference on Management of Data, pp. 979-990, 2014. doi:10.1145/2588555.2610518 <!-- [claim:C802] [@E002] -->
7. F. McSherry, M. Isard and D. G. Murray, "Scalability! But at what COST?" Proc. 15th Workshop on Hot Topics in Operating Systems (HotOS XV), USENIX, 2015. https://www.usenix.org/conference/hotos15/workshop-program/presentation/mcsherry <!-- [claim:C827] [@E027] -->
8. N. Sundaram, "GraphMat source code," Commit a892c36: the PageRank and Degree vertex programs and the SpMSpV kernel, 2015. https://github.com/narayanan2004/GraphMat <!-- [claim:C808] [@E008] -->
9. L. Page, S. Brin, R. Motwani and T. Winograd, "The PageRank citation ranking: Bringing order to the web," Technical Report 1999-66, Stanford InfoLab, 1999. http://ilpubs.stanford.edu:8090/422/ <!-- [claim:C807] [@E007] -->
10. M. Besta, M. Podstawski, L. Groner, E. Solomonik and T. Hoefler, "To push or to pull: On reducing communication and synchronization in graph computations," Proc. International Symposium on High-Performance Parallel and Distributed Computing, pp. 93-104, 2017. doi:10.1145/3078597.3078616 <!-- [claim:C826] [@E026] -->
11. A. Buluç and J. R. Gilbert, "On the representation and multiplication of hypersparse matrices," Proc. IEEE International Symposium on Parallel and Distributed Processing, pp. 1-11, 2008. doi:10.1109/IPDPS.2008.4536313 <!-- [claim:C809] [@E009] -->
12. A. Buluç and J. R. Gilbert, "The Combinatorial BLAS: Design, implementation, and applications," International Journal of High Performance Computing Applications 25(4), pp. 496-509, 2011. doi:10.1177/1094342011403516 <!-- [claim:C811] [@E011] -->
13. J. Kepner et al., "Mathematical foundations of the GraphBLAS," Proc. IEEE High Performance Extreme Computing Conference, pp. 1-9, 2016. doi:10.1109/HPEC.2016.7761646 <!-- [claim:C823] [@E023] -->
14. T. A. Davis, "Algorithm 1000: SuiteSparse:GraphBLAS: Graph algorithms in the language of sparse linear algebra," ACM Transactions on Mathematical Software 45(4), pp. 1-25, 2019. doi:10.1145/3322125 <!-- [claim:C824] [@E024] -->
15. Y. Zhang, M. Yang, R. Baghdadi, S. Kamil, J. Shun and S. Amarasinghe, "GraphIt: A high-performance graph DSL," Proceedings of the ACM on Programming Languages 2(OOPSLA), pp. 1-30, 2018. doi:10.1145/3276491 <!-- [claim:C822] [@E022] -->
16. S. Beamer, K. Asanović and D. Patterson, "The GAP benchmark suite," arXiv:1508.03619, 2015. https://arxiv.org/abs/1508.03619 <!-- [claim:C816] [@E016] -->
17. S. Williams, L. Oliker, R. Vuduc, J. Shalf, K. Yelick and J. Demmel, "Optimization of sparse matrix-vector multiplication on emerging multicore platforms," Proc. ACM/IEEE Conference on Supercomputing, pp. 1-12, 2007. doi:10.1145/1362622.1362674 <!-- [claim:C813] [@E013] -->
18. S. Williams, A. Waterman and D. Patterson, "Roofline: An insightful visual performance model for multicore architectures," Communications of the ACM 52(4), pp. 65-76, 2009. doi:10.1145/1498765.1498785 <!-- [claim:C817] [@E017] -->
19. J. D. McCalpin, "Memory bandwidth and machine balance in current high performance computers," IEEE Computer Society Technical Committee on Computer Architecture Newsletter, pp. 19-25, 1995. https://www.cs.virginia.edu/stream/ <!-- [claim:C828] [@E028] -->
20. M. Kreutzer, G. Hager, G. Wellein, H. Fehske and A. R. Bishop, "A unified sparse matrix data format for efficient general sparse matrix-vector multiplication on modern processors with wide SIMD units," SIAM Journal on Scientific Computing 36(5), pp. C401-C423, 2014. doi:10.1137/130930352 <!-- [claim:C803] [@E003] -->
21. S. Beamer, K. Asanović and D. Patterson, "Reducing PageRank communication via propagation blocking," Proc. IEEE International Parallel and Distributed Processing Symposium, pp. 820-831, 2017. doi:10.1109/IPDPS.2017.112 <!-- [claim:C818] [@E018] -->
22. Y. Zhang, V. Kiriansky, C. Mendis, S. Amarasinghe and M. Zaharia, "Making caches work for graph analytics," Proc. IEEE International Conference on Big Data, pp. 293-302, 2017. doi:10.1109/BigData.2017.8257937 <!-- [claim:C821] [@E021] -->
23. H. Wei, J. X. Yu, C. Lu and X. Lin, "Speedup graph processing by graph ordering," Proc. ACM SIGMOD International Conference on Management of Data, pp. 1813-1828, 2016. doi:10.1145/2882903.2915220 <!-- [claim:C819] [@E019] -->
24. V. Balaji and B. Lucia, "When is graph reordering an optimization? Studying the effect of lightweight graph reordering across applications and input graphs," Proc. IEEE International Symposium on Workload Characterization, pp. 203-214, 2018. doi:10.1109/IISWC.2018.8573478 <!-- [claim:C820] [@E020] -->
25. A. A. Hagberg, D. A. Schult and P. J. Swart, "Exploring network structure, dynamics, and function using NetworkX," Proc. 7th Python in Science Conference (SciPy 2008), pp. 11-15, 2008. https://networkx.org <!-- [claim:C806] [@E006] -->
26. L. Dagum and R. Menon, "OpenMP: An industry standard API for shared-memory programming," IEEE Computational Science and Engineering 5(1), pp. 46-55, 1998. doi:10.1109/99.660313 <!-- [claim:C825] [@E025] -->
27. J. Leskovec and A. Krevl, "SNAP Datasets: Stanford large network dataset collection," Stanford Network Analysis Project; dataset pages email-Enron and soc-LiveJournal1, 2014. http://snap.stanford.edu/data <!-- [claim:C805] [@E005] -->
28. D. Chakrabarti, Y. Zhan and C. Faloutsos, "R-MAT: A recursive model for graph mining," Proc. SIAM International Conference on Data Mining, pp. 442-446, 2004. doi:10.1137/1.9781611972740.43 <!-- [claim:C804] [@E004] -->
29. Intel Corporation, "Intel Core i7-14700 processor: product specifications," Intel ARK product database: Core i7-14700, memory specifications. https://ark.intel.com <!-- [claim:C830] [@E030] -->
30. T. Kassis, V. Agarwal, Y. He, D. Patel and A. M. Brueckner, "Scientific Agent Skills: A library of procedural knowledge for research agents," arXiv:2609.00065, 2026. doi:10.48550/arXiv.2609.00065 <!-- [claim:C829] [@E029] -->
31. Y. Song, Y. Song, T. Pfister and J. Yoon, "PaperOrchestra: A multi-agent framework for automated AI research paper writing," arXiv:2604.05018, 2026. https://arxiv.org/abs/2604.05018 <!-- [claim:C843] [@E043] -->
<!-- references:end -->
