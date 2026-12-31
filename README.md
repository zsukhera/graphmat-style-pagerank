# graphmat-style-pagerank

**From-scratch parallel PageRank as a generalized sparse matrix-vector multiply (SPMV), after [GraphMat](https://arxiv.org/abs/1503.07241) (Sundaram et al., 2015), with OpenMP load balancing, SIMD vectorization, and perf-based profiling.**

![C++](https://img.shields.io/badge/C%2B%2B-00599C?logo=cplusplus&logoColor=white)
![OpenMP](https://img.shields.io/badge/OpenMP-parallel-4c8eda)
![SIMD](https://img.shields.io/badge/SIMD-AVX2-7a4cda)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

> Semester project for **Parallel and Distributed Computing**, group PDC G Section, section B: Muhammad Mehdi (23i0048), Zain Sukhera (23i0750), Zaid Bin Umer (23i0671). Selected paper: *GraphMat: High Performance Graph Analytics Made Productive* (paper no. 7). Milestone 3: [technical report](SecG_B_7/GraphMat_Milestone3_Report_Paper7.pdf), [research paper](SecG_B_7/GraphMat_Research_Paper_Paper7.pdf), [slides](SecG_B_7/GraphMat_Milestone3_Slides_Paper7.pptx).

---

## Why this project

Graph frameworks let you write algorithms in the friendly **"think like a vertex"** style (GraphLab, Giraph), but an independent study (Satish et al.) found them running up to **an order of magnitude slower** than hand-optimized native code on the same hardware.

GraphMat closes that gap. It compiles an ordinary vertex program into a single **generalized SPMV**, so the user gets vertex-programming productivity and the backend gets HPC-grade sparse linear algebra. The paper reports that GraphMat is:

- **4–11×** faster than GraphLab and **2–4×** faster than CombBLAS
- **13–15×** scaling on 24 cores (vs. 8× GraphLab, 2–6× CombBLAS, 6–12× Galois)
- only **~1.2×** slower than hand-optimized native code

This repo re-implements that idea **from first principles** for one algorithm, PageRank. We then measure how much each parallel optimization contributes, on our own code and hardware.

## The core idea: a vertex program becomes an SPMV

Each PageRank iteration is one bulk-synchronous superstep. The SPMV's multiply and add are overloaded by user functions:

| Vertex-program step | SPMV role | PageRank |
|---|---|---|
| `SEND_MESSAGE` | input vector entry | `PR(u) / outdeg(u)` |
| `PROCESS_MESSAGE` | overloaded **×** | message × edge weight |
| `REDUCE` | overloaded **+** | sum |
| `APPLY` | post-SPMV update | `(1 − d)/N + d · sum` |

```mermaid
flowchart LR
    X["PR vector x_t"] --> SEND["SEND_MESSAGE<br/>x_t(u) / outdeg(u)"]
    SEND --> SPMV["Generalized SPMV over Aᵀ<br/>× → PROCESS_MESSAGE<br/>+ → REDUCE"]
    SPMV --> APPLY["APPLY<br/>(1−d)/N + d · sum"]
    APPLY --> CHK{"converged<br/>or max iters?"}
    CHK -- no --> X
    CHK -- yes --> OUT["Final ranks"]
```

In matrix form, with damping factor $d$, transposed adjacency matrix $A^\top$, and out-degree diagonal $D$:

$$
\mathbf{x}_{t+1} = \frac{1-d}{N}\,\mathbf{1} + d\,A^{\top} D^{-1}\,\mathbf{x}_t
$$

Iteration stops when $\lVert \mathbf{x}_{t+1} - \mathbf{x}_t \rVert$ (L1 or L∞) falls below a threshold, or when a maximum iteration count is reached.

## What we're building

Each stage is benchmarked before the next one starts, so every optimization's contribution can be measured on its own.

| # | Variant | Technique | What it isolates |
|---|---|---|---|
| 0 | **Serial baseline** (`serial`) | CSR of Aᵀ, single-threaded SPMV | Reference for correctness and speedup |
| 1 | **OpenMP static** (`static`) | `#pragma omp parallel for schedule(static)` over CSR rows | Naive parallelism; exposes load imbalance |
| 2 | **OpenMP dynamic** (`dynamic`) | K·T row chunks (K = 32 by default) + `schedule(dynamic)` | Load-balancing gain on power-law graphs |
| 3a | **ELLPACK scalar control** (`ell_scalar`) | Sliced ELLPACK layout, scalar loop, static schedule | Effect of the layout change alone |
| 3b | **SIMD** (`simd`) | Sliced ELLPACK layout, AVX2 gather intrinsics, static schedule | Vectorization gain over the scalar control |
| 4 | **Combined** (`combined`) | The `simd` kernel with dynamic scheduling | End-to-end best configuration |

CSR is the only sparse format the code reads. Stages 0–2 use it directly. Stages 3–4 build a sliced ELLPACK copy from it (SELL-4-σ, σ = 16,384), in which the four SIMD lanes work on four different rows. Plain ELLPACK pads every row to the longest one, which on `rmat-20` would take 154.5 GiB; the sliced layout stores 1.07× the edge count there and at most 1.01× on the two real graphs. The proposal planned `#pragma omp simd` first. GCC emitted no gather instruction for any of the three forms we tried, so the kernel uses AVX2 intrinsics.

### Research questions

1. **How large is the load-balancing gap?** The paper describes dynamic over-partitioning qualitatively. We measure static vs. dynamic scheduling directly.
2. **What does SIMD add on its own?** We reproduce the paper's ablation method (its Fig. 7) on our own implementation instead of citing its reported 1.2–1.9×.
3. **Does "fewer instructions, fewer stalls" still explain the speedup?** We profile every variant with hardware counters to check whether that holds for a simpler, non-DCSC implementation or whether a different bottleneck dominates.
4. **Does the scaling trend hold on smaller machines?** The paper reports results on 24 cores. We test every variant at 1–16 threads.

## Technical challenges

- **Irregular memory access:** SPMV indexes memory indirectly through index arrays. That defeats naive auto-vectorization and hurts cache locality.
- **Load imbalance:** power-law graphs have a few hub vertices with huge neighbor lists. With static partitioning, one thread grinds through a hub while the others sit idle. The paper attributes a 1.2–2.8× effect to this.
- **Floating-point reduction order:** parallel summation reorders floating-point operations, so correctness is checked within a numerical tolerance rather than bit-for-bit.
- **Vectorizing scattered accumulation:** the SIMD lanes read non-contiguous entries, which requires gather instructions or loop restructuring.

## Evaluation

**Baseline: GraphMat itself.** The reference for every speedup is the paper authors' own code: [GraphMat](https://github.com/narayanan2004/GraphMat) (commit `a892c36`) running its PageRank program. `baseline/pagerank_graphmat.cpp` keeps GraphMat's PageRank and degree programs unchanged and runs them through GraphMat's runtime, on the same graph our loader reads, with the damping set to ours and exactly the same number of iterations. It is timed at every thread count, so each variant is compared with GraphMat at its 1-thread time (speedup) and at the same thread count ("vs base"). GraphMat computes the same PageRank as our code, with two differences: it uses `float`, and it never updates a vertex that has no in-edges (that vertex keeps GraphMat's initial value). On `email-Enron`, where every vertex has an in-edge, its ranks match ours to L1 = 8e-7; on the other graphs a simulation of that one rule (`tools/graphmat_semantics.py`) reproduces the measured difference to every printed digit ([measured](results/machines/gha-ubuntu-24.04/graphmat_check.txt), [simulated](results/machines/gha-ubuntu-24.04/graphmat_semantics.txt)). Our serial variant remains the correctness reference.

**Machines:** every benchmark is run on more than one machine, and each machine's results go to `results/machines/<name>/`; `tools/compare_machines.py` puts them side by side.

**Correctness:** each parallel variant's converged PageRank vector is compared against the serial baseline and against [NetworkX `pagerank`](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank.html). The pass criterion is an L1 distance below `1e-6`. All 147 checks pass on Linux: every variant at 1, 3 and 16 threads on the three test graphs and `email-Enron`, plus a check against serial on `soc-LiveJournal1` (too large for NetworkX), where the largest L1 distance is 6.6e-15.

**Performance:** wall-clock time of the iteration loop for GraphMat and every variant, at 1, 2, 4, 8 and 16 threads on the lab machine and at 1, 2 and 4 on the cloud machines. Each point is the median of 10 runs of 20 fixed iterations.

**Profiling:** `perf stat` counts of instructions, cycles, cache misses and stall cycles per iteration, in the style of the paper's Fig. 6.

**Datasets** (edge counts after removing duplicate edges):

| Dataset | Vertices | Edges | Source | Purpose |
|---|---|---|---|---|
| `email-Enron` | 36,692 | 367,662 | [SNAP](https://snap.stanford.edu/data/) | Small real-world graph |
| `soc-LiveJournal1` | 4,847,571 | 68,993,773 | [SNAP](https://snap.stanford.edu/data/) | Large power-law social graph (full graph) |
| `rmat-20` | 1,048,576 | 16,087,413 | `tools/gen_rmat.py --scale 20`, Graph500 parameters, ids permuted | Synthetic graph whose static blocks are already balanced |

The test graphs in `tests/` (`tiny`, `edge_cases`, `rmat-10`) are used for correctness only.

## Results

### Against GraphMat, on three machines

GraphMat and our variants ran on three Linux machines. The lab machine is an Intel Core i7-14700 (8 P-cores with hyperthreading, 12 E-cores) with Ubuntu 26.04 and GCC 15.2, measured at 1–16 threads with `OMP_PLACES=cores OMP_PROC_BIND=close`, which puts threads 1–8 on one P-core each and threads 9–16 on E-cores. The other two are GitHub Actions machines ([workflow](.github/workflows/graphmat-baseline.yml)): an AMD EPYC 9V74 with GCC 13.3 and an Intel Xeon Platinum 8370C with GCC 11.4, each with 2 cores and 4 hardware threads. Per-machine tables and plots: [results/machines/](results/machines/); summary: [results/machines/summary.txt](results/machines/summary.txt).

![Speedup over GraphMat on soc-LiveJournal1, lab machine](results/machines/lab-i7-14700/speedup-soc-LiveJournal1.png)

Lab-machine plots for the other graphs: [email-Enron](results/machines/lab-i7-14700/speedup-email-Enron.png), [rmat-20](results/machines/lab-i7-14700/speedup-rmat-20.png).

ms per iteration (GraphMat time ÷ ours in brackets), at 1 thread and at each machine's highest thread count:

| Machine | Graph | GraphMat, 1 thread | Our serial | GraphMat, all threads | Our fastest, all threads |
|---|---|---|---|---|---|
| Intel Core i7-14700, 16 threads | `email-Enron` | 1.88 | 0.309 (6.07×) | 0.510 | 0.075 (`dynamic`, 6.80×) |
| Intel Core i7-14700, 16 threads | `rmat-20` | 67.5 | 24.1 (2.80×) | 7.93 | 2.92 (`dynamic`, 2.72×) |
| Intel Core i7-14700, 16 threads | `soc-LiveJournal1` | 370 | 117 (3.16×) | 38.4 | 17.6 (`combined`, 2.18×) |
| AMD EPYC 9V74, 4 threads | `email-Enron` | 2.76 | 0.467 (5.92×) | 1.24 | 0.147 (`combined`, 8.41×) |
| AMD EPYC 9V74, 4 threads | `rmat-20` | 101 | 35.2 (2.86×) | 45.3 | 10.5 (`ell_scalar`, 4.32×) |
| AMD EPYC 9V74, 4 threads | `soc-LiveJournal1` | 541 | 219 (2.46×) | 228 | 77.7 (`dynamic`, 2.94×) |
| Intel Xeon 8370C, 4 threads | `email-Enron` | 3.43 | 0.587 (5.84×) | 2.02 | 0.227 (`dynamic`, 8.89×) |
| Intel Xeon 8370C, 4 threads | `rmat-20` | 126 | 47.9 (2.63×) | 62.2 | 27.2 (`ell_scalar`, 2.29×) |
| Intel Xeon 8370C, 4 threads | `soc-LiveJournal1` | 710 | 227 (3.13×) | 310 | 101 (`dynamic`, 3.07×) |

Our code is faster than GraphMat on all three machines, on every graph and at every thread count: 2.2–15.3× for our fastest variant at the same thread count, and 2.5–6.1× for our serial loop against single-threaded GraphMat. GraphMat scales better than our code. On the lab machine it speeds up 9.6× on `soc-LiveJournal1` and 8.5× on `rmat-20` from 1 to 16 threads, so our lead on `soc-LiveJournal1` shrinks from 3.9× at 1 thread to 2.2× at 16. The paper reports GraphMat within about 1.2× of hand-written code; the gap here is larger. The counters below show where it comes from; we also build GraphMat with g++, where its authors used the Intel compiler.

### Hardware counters: GraphMat against our code (lab machine)

`perf stat` counts per iteration on `soc-LiveJournal1` at 1 thread, in millions ([all rows](results/machines/lab-i7-14700/perf.csv)):

| Code | Instructions | Cycles | IPC | Stall cycles | L3-miss stalls |
|---|---|---|---|---|---|
| GraphMat | 5,579.7 | 1,961.6 | 2.85 | 380.3 | 26.9 |
| `static` | 500.3 | 562.4 | 0.89 | 317.6 | 239.7 |
| `simd` | 250.0 | 507.8 | 0.49 | 350.9 | 267.7 |
| `combined` | 250.0 | 507.5 | 0.49 | 349.2 | 268.8 |

GraphMat executes 11× the instructions of our CSR loop (about 81 per edge against 7) and runs them at 2.85 per cycle, so it needs 3.5× the cycles. It loses a ninth as many cycles to L3 misses as our variants do. Our kernels are bound by memory latency and GraphMat by instruction count.

### Scaling to 16 threads and the ablation (lab machine)

Speedup at 8 / 16 threads: GraphMat over its own 1-thread time, our variants over our serial code. Full tables: [results/machines/lab-i7-14700/benchmarks.txt](results/machines/lab-i7-14700/benchmarks.txt).

| Code | `email-Enron` | `rmat-20` | `soc-LiveJournal1` |
|---|---|---|---|
| GraphMat | 3.93 / 3.68 | 6.08 / 8.51 | 7.61 / 9.63 |
| `static` | 2.97 / 3.09 | 6.14 / 5.58 | 2.45 / 3.42 |
| `dynamic` | 4.68 / 4.12 | 6.23 / **8.25** | 5.22 / 6.44 |
| `ell_scalar` | 3.47 / 3.19 | 6.92 / 5.31 | 2.96 / 3.95 |
| `simd` | 3.81 / 3.36 | 7.66 / 4.98 | 3.09 / 4.21 |
| `combined` | **5.33** / 2.21 | 7.69 / 7.59 | 6.42 / **6.63** |

Answers to the research questions:

1. **Load balancing is the largest effect among our variants.** `dynamic` is up to 2.13× faster than `static` on `soc-LiveJournal1` and 1.58× on `email-Enron` (both at 8 threads). Under the static schedule the heaviest thread holds 4.1× (LiveJournal) and 6.5× (Enron) the mean edge count at 16 threads. On `rmat-20`, where that ratio is 1.07, the two schedules are within 6% of each other from 2 to 8 threads; the 1.48× gap at 16 threads likely comes from the slower E-cores, which the static schedule cannot work around.
2. **SIMD's gain depends on the processor.** `ell_scalar` ÷ `simd` at 1 thread is 1.05–1.10 on the lab machine; on `email-Enron` it is 0.81 on the AMD machine and 0.32 on the Intel Xeon. The layout change does more at low thread counts: 2.3× over CSR on `email-Enron` at 1 thread.
3. **Against hand-written code, "fewer instructions" reverses and "fewer stalls" holds.** GraphMat executes 11× our instructions but stalls far less on L3 misses (table above). Within our variants the ELLPACK layout and AVX2 halve the instructions (500 M to 250 M per iteration), yet cycles fall only 10%, because 240–269 M cycles per iteration wait on L3 misses.
4. **Scaling stops short of the paper's.** Our best speedups over our serial code are 8.25× (`rmat-20`), 6.63× (`soc-LiveJournal1`) and 5.33× (`email-Enron`, 8 threads). GraphMat itself reaches 8.51× and 9.63× on the two large graphs on this machine, against its reported 13–15× on 24 cores. On `email-Enron` an iteration takes about 0.1 ms, so at 16 threads fork/join overhead and the slower E-cores dominate.

An earlier run of our variants on the lab machine, against our serial code, has the partitions-per-thread sweep and the counters for all six variants: [results/benchmarks.txt](results/benchmarks.txt), [results/linux_check_results.txt](results/linux_check_results.txt), [results/perf.csv](results/perf.csv).

## BFS and SSSP: the same pipeline on two more algorithms

The GraphMat paper also evaluates breadth-first search and single-source shortest paths. Both now go through the pipeline PageRank went through: six variants each, a correctness harness, GraphMat's own program as the baseline, and the same benchmark and `perf` scripts. Both were measured on the lab machine ([results](#bfs-and-sssp-results-lab-machine)).

Both are the same pull over the CSR of Aᵀ as PageRank, with a different pair of operations in the inner loop, repeated until a sweep changes nothing:

| | PageRank | BFS | SSSP |
|---|---|---|---|
| One sweep | one power iteration | one BFS level | one Bellman-Ford round |
| Inner loop | `sum += c[u]` | `if depth[u] == level`: take `level + 1`, stop | `best = min(best, dist[u] + w(u, v))` |
| Vertices that read their edges | all | those without a depth | all |
| Values | `double` | 32-bit integer | 32-bit integer |
| Binaries | `pagerank_*` | `bfs_*` | `sssp_*` |

The six variants (`serial`, `static`, `dynamic`, `ell_scalar`, `simd`, `combined`) mean what they mean for PageRank, and the sliced ELLPACK layout is the same SELL-4-σ one, unchanged. Three things differ from PageRank and matter when reading the results:

- **GraphMat does less work per sweep here.** In PageRank every vertex is active in every iteration, so GraphMat's sparse-vector machinery had nothing to save. In BFS and SSSP it sends only from the vertices that changed in the previous sweep, while our variants still pull over every vertex: BFS skips a vertex that already has a depth and stops at the first in-neighbor on the frontier, and SSSP reads every edge in every round. The comparison therefore asks whether a simple dense kernel still wins when the framework's bookkeeping has something to save.
- **The results are integers, so they are compared exactly.** Every variant must give the same depth or distance at every vertex as the serial code, the serial code the same as NetworkX, and GraphMat the same as the serial code. There is no tolerance.
- **The time is of a whole run, not of an iteration.** A run starts at one source vertex (by default the vertex with the most out-edges) and ends when a sweep changes nothing. Sweeps differ in cost, so the benchmark reports the median time of the whole run over 10 runs.

SSSP needs edge weights and the graph files have none, so each edge gets an integer weight in 1–255 computed from its two endpoints ([src/sssp_weights.h](src/sssp_weights.h)); our variants, GraphMat and the NetworkX check all compute it the same way. The SIMD kernels use four 32-bit lanes (128-bit gathers), not the eight an AVX2 register could hold, because the layout is the one PageRank uses.

```bash
make && make test                                       # the BFS and SSSP harness runs after the PageRank one
bin/bfs_static    data/email-Enron.txt -t 8 -r 10       # depths from the default source
bin/sssp_combined data/email-Enron.txt -t 8 -r 10 -s 0 -o dist.txt
ALGO=bfs  bench/run_bench.sh                            # results/benchmarks-bfs.txt and .csv
ALGO=sssp bench/run_perf.sh data/soc-LiveJournal1.txt   # results/perf-sssp.csv
```

The options are `-t`, `-r`, `-p` and `-o` as for PageRank, plus `-s V` for the source vertex. The output file holds one `vertex distance` line per vertex, with `-1` for a vertex the source cannot reach.

### BFS and SSSP results (lab machine)

Both algorithms ran on the lab machine (Intel Core i7-14700, GCC 15.2) at 1–16 threads with `bench/lab_bfs_sssp.sh`; the log is [lab_bfs_sssp.log](lab_bfs_sssp.log) and the files are in [results/machines/lab-i7-14700/](results/machines/lab-i7-14700/). The checks all pass: 127 of 127 tests for each algorithm ([BFS](results/machines/lab-i7-14700/tests-bfs.txt), [SSSP](results/machines/lab-i7-14700/tests-sssp.txt)); GraphMat's distances equal ours at every vertex of the three benchmark graphs, after the same number of sweeps ([BFS](results/machines/lab-i7-14700/graphmat_check-bfs.txt), [SSSP](results/machines/lab-i7-14700/graphmat_check-sssp.txt)); and only `simd` and `combined` contain gather instructions.

![Speedup over GraphMat, SSSP on soc-LiveJournal1, lab machine](results/machines/lab-i7-14700/speedup-sssp-soc-LiveJournal1.png)

Other plots: SSSP on [email-Enron](results/machines/lab-i7-14700/speedup-sssp-email-Enron.png) and [rmat-20](results/machines/lab-i7-14700/speedup-sssp-rmat-20.png); BFS on [soc-LiveJournal1](results/machines/lab-i7-14700/speedup-bfs-soc-LiveJournal1.png), [email-Enron](results/machines/lab-i7-14700/speedup-bfs-email-Enron.png) and [rmat-20](results/machines/lab-i7-14700/speedup-bfs-rmat-20.png).

ms per whole run (GraphMat time ÷ ours in brackets), at 1 and at 16 threads. Every variant and thread count: [benchmarks-bfs.txt](results/machines/lab-i7-14700/benchmarks-bfs.txt), [benchmarks-sssp.txt](results/machines/lab-i7-14700/benchmarks-sssp.txt).

| Algorithm | Graph | Sweeps | GraphMat, 1 thread | Our serial | GraphMat, 16 threads | Our fastest, 16 threads |
|---|---|---|---|---|---|---|
| BFS | `email-Enron` | 9 | 3.59 | 0.758 (4.73×) | 1.40 | 0.196 (`static`, 7.12×) |
| BFS | `rmat-20` | 6 | 100 | 36.6 (2.74×) | 17.8 | 3.28 (`dynamic`, 5.43×) |
| BFS | `soc-LiveJournal1` | 14 | 931 | 326 (2.85×) | 201 | 43.9 (`dynamic`, 4.58×) |
| SSSP | `email-Enron` | 19 | 13.8 | 5.08 (2.72×) | 4.15 | 0.671 (`dynamic`, 6.18×) |
| SSSP | `rmat-20` | 13 | 289 | 245 (1.18×) | 43.6 | 39.2 (`dynamic`, 1.11×) |
| SSSP | `soc-LiveJournal1` | 39 | 4236 | 3457 (1.23×) | 653 | 487 (`combined`, 1.34×) |

**BFS: every variant is faster than GraphMat's BFS** on every graph at every thread count, by 1.6–8.5×, and our serial loop is 2.7–4.7× faster than GraphMat on one thread. The sliced ELLPACK layout costs time on `soc-LiveJournal1`: static CSR is 1.2–1.4× faster than `ell_scalar` at every thread count, and `ell_scalar` executes 49% more instructions.

**SSSP is closer, and on `soc-LiveJournal1` only the dynamically scheduled variants stay ahead.** On `email-Enron` every variant is 2.3–8.2× faster than GraphMat. On `rmat-20` every variant leads by 1.1–1.8× up to 8 threads, and at 16 threads only `dynamic` (1.11×) and `combined` (1.06×) still do. On `soc-LiveJournal1` every variant leads on one thread, but `static` and `ell_scalar` fall behind GraphMat from 2 threads and `simd` from 4. GraphMat time ÷ ours for SSSP on `soc-LiveJournal1` (below 1 means GraphMat is faster):

| Variant | 1 thread | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `static` | 1.22 | 0.96 | 0.75 | 0.66 | 0.67 |
| `dynamic` | 1.21 | 1.30 | 1.35 | 1.28 | 1.25 |
| `ell_scalar` | 1.33 | 0.90 | 0.71 | 0.60 | 0.71 |
| `simd` | 1.64 | 1.15 | 0.89 | 0.73 | 0.82 |
| `combined` | 1.64 | 1.77 | 1.82 | 1.48 | 1.34 |

`dynamic` is up to 1.95× faster than `static` here, so load balancing decides the result. SIMD alone (`ell_scalar` ÷ `simd` at 1 thread) gains 1.12–1.42× in SSSP and 1.04–1.53× in BFS.

**Hardware counters** on `soc-LiveJournal1` at 1 thread ([perf-bfs.csv](results/machines/lab-i7-14700/perf-bfs.csv), [perf-sssp.csv](results/machines/lab-i7-14700/perf-sssp.csv); counts per whole run): in BFS GraphMat executes 7.8× the instructions of our CSR loop and also loses more cycles to L3 misses than our variants. In SSSP it executes only 2.2× our CSR loop's instructions and loses 1.3 billion cycles to L3 misses against our 3.0–8.8 billion. As in PageRank, our SSSP kernels wait on memory: SIMD removes 60% of `ell_scalar`'s instructions but 21% of its cycles.

These results are from one machine and one source vertex per graph. The [technical report](SecG_B_7/GraphMat_Milestone3_Report_Paper7.pdf) has them in Section 8 and Tables A7–A9.

### Running BFS and SSSP on the benchmark machine

One script does the whole run. Expect a few hours, on a machine with nothing else running:

```bash
git pull
./setup.sh --large                                   # only if the machine is not set up yet
sudo apt install mpich libboost-serialization-dev bc
sudo sysctl -w kernel.perf_event_paranoid=1          # for the hardware counters; set it back afterwards
bench/lab_bfs_sssp.sh 2>&1 | tee lab_bfs_sssp.log
```

It builds our variants and the GraphMat baselines, records which binaries contain gather instructions, runs the tests, checks GraphMat's distances against ours on the three benchmark graphs, benchmarks at 1–16 threads, draws the speedup plots and collects the hardware counters. Results go to `results/machines/lab-i7-14700/` next to the PageRank ones, under new names (`benchmarks-bfs.txt`, `perf-sssp.csv`, and so on), so nothing there is overwritten. Commit the new files and the log when it finishes. The script stops at the first failed test or distance mismatch; if `perf` cannot read the counters it says so and finishes the rest.

The two cloud machines run the same steps, without the counters, from the repository's Actions tab: workflow `graphmat-baseline`, with `["bfs", "sssp"]` as the algorithm list.

## Roadmap

- [x] Paper analysis and project proposal (Milestone 2)
- [x] Serial baseline: graph loader, CSR builder, SPMV PageRank
- [x] Correctness harness (serial and NetworkX cross-checks), every variant at 1, 3 and 16 threads
- [x] Stage 1: OpenMP static scheduling
- [x] Stage 2: OpenMP dynamic scheduling with over-partitioning (CSR)
- [x] Stage 3: sliced ELLPACK layout, scalar control variant, AVX2 kernel
- [x] Stage 4: combined variant (dynamic scheduling + AVX2 kernel)
- [x] Tooling: 1–16 thread sweep in the benchmark script, `perf` script, speedup plots, edges-per-thread analysis, resumable dataset download
- [x] Linux check: GCC 13.3 (WSL2) and GCC 15.2 (benchmark machine), no warnings, clean under ASan and UBSan
- [x] Benchmark machine: Intel Core i7-14700, 20 cores
- [x] Second real-world graph: `soc-LiveJournal1`
- [x] Partitions-per-thread sweep (K = 32), then final benchmarks at 1–16 threads
- [x] `perf` profiling on `soc-LiveJournal1` at 1 and 16 threads
- [x] Final report (Milestone 3), first version against the serial baseline
- [x] GraphMat baseline: the paper's PageRank run through our driver (`make graphmat`)
- [x] Build and check the GraphMat baseline on Linux (its ranks against ours)
- [x] Benchmarks against GraphMat on two machines (GitHub Actions, up to 4 threads)
- [x] Report, paper, slides and this README updated with the GraphMat comparison
- [x] GraphMat on the lab machine: 1–16 threads and `perf` counters
- [x] BFS and SSSP: six variants each, distance harness (NetworkX and serial), GraphMat's BFS and SSSP as baselines
- [x] BFS and SSSP on the lab machine: benchmarks at 1–16 threads and `perf` counters (`bench/lab_bfs_sssp.sh`)
- [x] Report, paper, slides and this README updated with the BFS and SSSP results

## Scope

**In scope:** PageRank, which exercises the full generalized-SPMV pipeline, and BFS and SSSP through the same pipeline. The work is limited to single-node shared memory, which matches the paper's own evaluation.

**Out of scope:** triangle counting and collaborative filtering; multi-node/distributed execution; and GPU/OpenCL, which is left as future work.

## Getting started

### Requirements

- Linux (native or WSL2) on an x86-64 CPU with AVX2
- GCC with OpenMP support (C++17), `make`, `curl`
- Python 3 with `venv`, for the NetworkX correctness checks
- Linux `perf`, for the profiling stage only
- For the GraphMat baseline: `git`, MPICH and the Boost serialization library

Tested with GCC 13.3 (on WSL2) and GCC 15.2 (Ubuntu 26.04, the benchmark machine): both build with no warnings and pass every test. Python packages: NetworkX 3.0 or newer, NumPy, SciPy and Matplotlib (`requirements.txt`).

On Ubuntu/Debian:

```bash
sudo apt install build-essential curl python3 python3-venv
sudo apt install linux-tools-generic   # optional: perf
```

### First-time setup

```bash
git clone <this-repo-url>
cd graphmat-style-pagerank
./setup.sh
```

`setup.sh` is safe to re-run, and finished steps are skipped. It does four things:

1. **Checks the toolchain:** confirms `g++` can build C++17 with OpenMP, and reports AVX2 support, the core count, and whether `perf` hardware counters work.
2. **Creates `.venv/`:** installs NetworkX, NumPy, SciPy and Matplotlib from `requirements.txt`.
3. **Downloads `email-Enron`** from SNAP into `data/`.
4. **Builds** every variant into `bin/`.

Add `--large` to also download `soc-LiveJournal1` (~250 MB compressed, ~1 GB unpacked) for the benchmarking runs:

```bash
./setup.sh --large
```

Then activate the Python environment in each new shell:

```bash
source .venv/bin/activate
```

> **WSL2 note:** WSL2 usually doesn't expose the CPU's hardware counters, so `perf stat` won't work there. Timing runs are fine on WSL2. Run the profiling stage on a native Linux machine.

### Build commands

Each `src/<name>.cpp` builds into its own executable `bin/<name>`, with `src/common.h` shared by all of them.

| Command | What it does |
|---|---|
| `make` | Optimized build (`-O3 -march=native -fopenmp`) of every variant into `bin/` |
| `make debug` | AddressSanitizer + UBSan build into `bin/debug/`, for catching memory bugs |
| `make test` | Build, then check every variant against NetworkX and the serial baseline |
| `make data` | Download `email-Enron` into `data/` |
| `make data-large` | Download `soc-LiveJournal1` into `data/` (resumes an interrupted download) |
| `make data-rmat` | Generate `rmat-20` into `data/` |
| `make graphmat` | Fetch GraphMat (pinned commit) into `third_party/` and build the baselines `bin/graphmat/pagerank_graphmat`, `bfs_graphmat` and `sssp_graphmat` |
| `make bench` | Time every PageRank variant at 1–16 threads; writes `results/benchmarks.txt` and `.csv` (`make bench ALGO=bfs` or `ALGO=sssp` for the others) |
| `make clean` | Remove `bin/` |
| `make help` | List these targets |

### Running a variant

```bash
bin/pagerank_static data/email-Enron.txt -t 4 -r 10 -o ranks.txt
```

| Option | Meaning |
|---|---|
| `-o FILE` | write one `vertex rank` line per vertex |
| `-t N` | OpenMP threads (default: `OMP_NUM_THREADS`, else all cores) |
| `-r N` | run N times; report the median time (and the minimum) |
| `-i N` | maximum iterations (default 1000) |
| `-e EPS` | L1 convergence threshold (default 1e-10); `0` runs exactly `-i` iterations |
| `-d D` | damping factor (default 0.85) |
| `-p K` | partitions per thread, K >= 1 (default 32); used by `dynamic` and `combined` |

A run that stops at `-i` without converging is flagged in the output and on stderr.

### Input format

A SNAP-style directed edge list: one `u v` pair per line (source, then target), separated by spaces or tabs. Lines starting with `#` and blank lines are skipped, and Windows line endings are accepted. Vertex ids are non-negative integers used directly as indices, so the graph has `max id + 1` vertices. Repeated edges are removed and self-loops are kept, as in NetworkX's `DiGraph`. Example ([tests/tiny.txt](tests/tiny.txt)):

```
# FromNodeId	ToNodeId
0	1
0	2
1	2
2	0
3	2
3	4
4	2
4	5
```

### Expected output

`bin/pagerank_static tests/tiny.txt -t 2 -o ranks.txt` prints the run summary and the top vertices (the times depend on the machine):

```
variant:     static
graph:       tests/tiny.txt
vertices:    6
edges:       8
dangling:    1
threads:     2
iterations:  45
time (s):    ...
time/iter:   ...
iter min/max: ... ...
rank sum:    1.000000000000
top 6 vertices:
  vertex  rank
       2  0.357757
       0  0.336454
       1  0.175354
       5  0.0519595
       4  0.0461143
       3  0.0323609
ranks written to ranks.txt
```

`ranks.txt` holds one `vertex rank` line per vertex, in vertex order. Every variant prints the same ranks to within 1e-6 (L1); `rank sum` is always 1. With `-i 20 -e 0` the iteration line reads `20 (fixed count, -e 0)`, and with `-r N` the summary adds the fastest and slowest of the N runs.

### Demonstration

A short demo that needs only the bundled test graphs and `email-Enron` (downloaded by `setup.sh`):

```bash
make test                                                     # every variant at 1, 3 and 16 threads, all PASS
bin/pagerank_serial   data/email-Enron.txt -i 20 -e 0 -r 5    # baseline time per iteration
bin/pagerank_static   data/email-Enron.txt -t 8 -i 20 -e 0 -r 5
bin/pagerank_dynamic  data/email-Enron.txt -t 8 -i 20 -e 0 -r 5   # load balancing
bin/pagerank_combined data/email-Enron.txt -t 8 -i 20 -e 0 -r 5   # + sliced ELLPACK and AVX2
python tools/edge_balance.py data/email-Enron.txt             # why static scheduling is unbalanced
```

To reproduce the published numbers, pin the threads the same way:

```bash
export OMP_PLACES=cores OMP_PROC_BIND=close
make bench
# perf needs kernel.perf_event_paranoid <= 1; stall event names are CPU-specific
EVENTS="instructions,cycles,cache-references,cache-misses,cycle_activity.stalls_total,cycle_activity.stalls_l3_miss" \
    bench/run_perf.sh data/soc-LiveJournal1.txt
python tools/plot_bench.py results/benchmarks.csv -o results
```

### The GraphMat baseline, on several machines

```bash
sudo apt install mpich libboost-serialization-dev
make graphmat
# same graph, same damping, same iteration count as our variants
bin/graphmat/pagerank_graphmat data/email-Enron.txt -t 4 -o ranks_graphmat.txt
bin/pagerank_serial            data/email-Enron.txt      -o ranks_serial.txt
python tools/compare_ranks.py ranks_graphmat.txt ranks_serial.txt   # rank order must agree
# on each machine (make bench picks GraphMat as the baseline once it is built)
export OMP_PLACES=cores OMP_PROC_BIND=close
MACHINE=<name> OUT_DIR=results/machines/<name> bench/run_bench.sh
python tools/compare_machines.py results/machines/*/benchmarks.csv
# hardware counters for GraphMat and three of our variants (native Linux only)
VARIANTS="graphmat/pagerank_graphmat pagerank_static pagerank_simd pagerank_combined" \nEVENTS="instructions,cycles,cache-references,cache-misses,cycle_activity.stalls_total,cycle_activity.stalls_l3_miss" \n    OUT_DIR=results/machines/<name> bench/run_perf.sh data/soc-LiveJournal1.txt
```

The GraphMat binary checks on every run that its degree program finds the same out-degree for every vertex as our loader, and stops with an error otherwise. It is a single-process MPI program, so it runs without `mpirun`.

### Repository layout

```
src/common.h        graph loader + transposed-CSR builder shared by all variants
src/driver.h        shared CLI, timing and output (each variant calls run_variant)
src/sell.h          sliced-ELLPACK layout + builder (SELL-C-sigma) for SIMD variants
src/source_driver.h shared CLI, timing and output of the BFS and SSSP variants
src/sssp_weights.h  SSSP edge weights, computed from each edge's endpoints
src/*.cpp           one variant per file → bin/<name> (pagerank_*, bfs_*, sssp_*)
tests/tiny.txt      6-node hand-made graph (hub, cycle, source, dangling node)
tests/edge_cases.txt duplicate edges, self-loop, isolated ids, many dangling nodes
tests/rmat-10.txt   1,024-vertex RMAT graph
tests/run_tests.sh  correctness harness (run via make test)
tests/check_ranks.py compares a ranks file to NetworkX or to another ranks file
tests/run_dist_tests.sh correctness harness for BFS and SSSP (also run via make test)
tests/check_dist.py compares a distances file to NetworkX or to another distances file
bench/run_bench.sh  thread sweep, median of N runs → results/benchmarks.txt, .csv
bench/run_perf.sh   per-iteration perf counters → results/perf.csv
bench/lab_bfs_sssp.sh the whole BFS and SSSP run for the benchmark machine
tools/gen_rmat.py   Graph500-style RMAT generator
tools/edge_balance.py heaviest static block's edges ÷ mean, per thread count
tools/sell_padding.py ELLPACK stored slots ÷ edges for several σ
tools/plot_bench.py speedup plots → results/speedup-<graph>.png
tools/compare_ranks.py rank-order agreement of two ranks files (GraphMat vs ours)
tools/compare_machines.py baseline vs our fastest variant, per machine
baseline/pagerank_graphmat.cpp GraphMat's PageRank (the baseline) run through our driver
baseline/bfs_graphmat.cpp, sssp_graphmat.cpp GraphMat's BFS and SSSP, likewise
third_party/GraphMat GraphMat source, fetched by make graphmat (git-ignored)
results/            benchmark tables, perf counters, plots, run logs
results/machines/   one folder of benchmark results per machine
SecG_B_7/           Milestone 2 proposal and slides; Milestone 3 report, research paper and slides
data/               downloaded SNAP graphs (git-ignored)
setup.sh            first-time setup
requirements.txt    Python packages for the correctness checks and plots
```

## Team

| Member | Work |
|---|---|
| Muhammad Mehdi (23i0048) | Parallel kernels: Stage 2 dynamic scheduling with over-partitioning; Stage 3 sliced ELLPACK layout, scalar control variant and AVX2 gather kernel; Stage 4 combined variant; implementation plan; GraphMat baseline driver and the cloud-machine runs; sanitizer and gather-instruction checks; the BFS and SSSP variants, their GraphMat baseline drivers, the distance tests and the run script |
| Zain Sukhera (23i0750) | Foundation and validation: repository, Makefile, setup script, dataset downloads; graph loader and CSR builder; serial variant; Stage 1 static variant; correctness harness; Linux validation (GCC 13.3, 15.2); the first lab-machine runs; comparison of GraphMat's ranks with ours and the simulation of its update rule; the BFS and SSSP runs on the lab machine |
| Zaid Bin Umer (23i0671) | Measurement and analysis: benchmark and `perf` scripts; edge-balance, ELLPACK-padding and plotting tools; partitions-per-thread sweep; GraphMat runs and hardware counters on the lab machine and the analysis of the results; final report, research paper and slides |

All three members analysed the paper and wrote the Milestone 2 proposal and slides together.

## References and attribution

```bibtex
@misc{sundaram2015graphmat,
  title  = {GraphMat: High Performance Graph Analytics Made Productive},
  author = {Sundaram, Narayanan and Satish, Nadathur and Patwary, Md Mostofa Ali and
            Dulloor, Subramanya R. and Vadlamudi, Satya Gautam and Das, Dipankar and Dubey, Pradeep},
  year   = {2015},
  eprint = {1503.07241},
  archivePrefix = {arXiv}
}
```

- **Datasets:** [Stanford Large Network Dataset Collection (SNAP)](https://snap.stanford.edu/data/) and the Graph500 RMAT generator, used for benchmarking under their respective licenses.
- **Tools and libraries:** OpenMP (GCC), `objdump` to check which binaries contain gather instructions, Linux `perf`; NetworkX, NumPy, SciPy and Matplotlib for the correctness checks, generators and plots.
- **AI tools:** Claude (Anthropic), through Claude Code, was used as a programming and writing assistant: it drafted code, scripts and documentation, checked the experiment logs, and helped write the report, paper, slides and this README. The open-source [humanizer](https://github.com/blader/humanizer) skill (MIT licence) was used to edit the prose. The group reviewed, built, tested and measured all code, and every reported number comes from our own runs.
- **ELLPACK layout:** M. Kreutzer, G. Hager, G. Wellein, H. Fehske, A. R. Bishop, "A Unified Sparse Matrix Data Format for Efficient General Sparse Matrix-Vector Multiplication on Modern Processors with Wide SIMD Units," *SIAM J. Sci. Comput.* 36(5), 2014. Format description only.
- **GraphMat code (baseline only):** `baseline/pagerank_graphmat.cpp` contains GraphMat's PageRank and degree programs, copied unchanged from its `src/PageRank.cpp`, and `baseline/bfs_graphmat.cpp` and `baseline/sssp_graphmat.cpp` contain its BFS and SSSP programs, copied unchanged from its `src/BFS.cpp` and `src/SSSP.cpp`. They compile against GraphMat's headers, which `make graphmat` fetches from [github.com/narayanan2004/GraphMat](https://github.com/narayanan2004/GraphMat). GraphMat is © 2015 Intel Corporation, BSD 3-clause licence; the notice is kept in each file.
- **Our code:** the variants in `src/` contain no GraphMat code. The sparse-matrix format, SPMV kernel, and all parallelization code are written independently from the algorithm description in the paper.
