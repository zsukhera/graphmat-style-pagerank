# Experimental log: GraphMat-style PageRank

Every number below is taken from the result files of the repository.

## Setup

- Codes: GraphMat (commit a892c36, its PageRank and Degree programs unchanged, run through a short driver) and our six variants: serial, static, dynamic, ell_scalar, simd, combined.
- Settings: damping 0.85, 20 fixed iterations, timing of the iteration loop only, median of 10 runs. Compiler flags -O3 -march=native -fopenmp.
- Machines: Intel Core i7-14700 (lab; 8 P + 12 E cores, 28 threads, 33 MiB L3, GCC 15.2; threads 1, 2, 4, 8, 16; OMP_PLACES=cores OMP_PROC_BIND=close), AMD EPYC 9V74 cloud VM (2 cores, 4 threads, 32 MiB L3, GCC 13.3; threads 1, 2, 4), Intel Xeon Platinum 8370C cloud VM (2 cores, 4 threads, 48 MiB L3, GCC 11.4; threads 1, 2, 4).
- Hardware counters: perf stat on the lab machine, soc-LiveJournal1, (count at 110 iterations - count at 10 iterations) / 100. Stall counters exist on the performance cores only.
- Source files: results/machines/<machine>/benchmarks.csv, results/machines/lab-i7-14700/perf.csv, results/machines/gha-ubuntu-*/graphmat_check.txt and graphmat_semantics.txt, results/linux_check_results.txt.

## Graphs (after removing duplicate edges)

| Graph | Vertices | Edges | Max in-degree | No in-edges | Source |
|---|---:|---:|---:|---:|---:|
| email-Enron | 36,692 | 367,662 | 1,383 | 0 | SNAP |
| rmat-20 | 1,048,576 | 16,087,413 | 39,547 | 501,411 | R-MAT, scale 20 |
| soc-LiveJournal1 | 4,847,571 | 68,993,773 | 13,906 | 358,331 | SNAP |

## Parameter choice: K, partitions per thread (median ms per iteration, 16 threads, lab machine)

| K | LJ, dynamic | LJ, combined | Enron, dynamic | Enron, combined |
|---|---:|---:|---:|---:|
| 1 | 34.30 | 33.53 | 0.156 | 0.811 |
| 2 | 24.90 | 26.41 | 0.125 | 0.755 |
| 4 | 20.60 | 21.95 | 0.094 | 0.614 |
| 8 | 21.49 | 19.32 | 0.095 | 0.248 |
| 16 | 18.13 | 17.86 | 0.103 | 0.178 |
| 32 (chosen) | 18.03 | 17.68 | 0.084 | 0.138 |
| 64 | 17.65 | 17.59 | 0.087 | 0.112 |

## Parameter choice: sorting window of SELL-4-sigma (stored slots / edges)

| σ | email-Enron | rmat-20 | soc-LiveJournal1 |
|---|---:|---:|---:|
| 4 (no sorting) | 2.180 | 3.597 | 2.005 |
| 1,024 | 1.036 | 1.384 | 1.031 |
| 4,096 | 1.018 | 1.178 | 1.013 |
| 16,384 (chosen) | 1.007 | 1.074 | 1.005 |
| 65,536 | 1.006 | 1.032 | 1.002 |
| N (full sort) | 1.006 | 1.007 | 1.000 |

## Rank comparison, GraphMat against ours, 100 iterations (* = test graph)

| Graph | Vertices without in-edges | L1 distance | Spearman ρ | Top-k shared |
|---|---:|---:|---:|---:|
| tiny* | 1 of 6 | 5.375e-02 | 0.7714 | 6 of 6 |
| edge_cases* | 3 of 10 | 2.262e-01 | 0.8113 | 10 of 10 |
| rmat-10* | 320 of 1,024 | 1.008e-01 | 0.7885 | 99 |
| email-Enron | 0 | 7.96e-07 | 1.0000 | 100 |
| rmat-20 | 501,411 | 1.482e-01 | 0.2845 | 97 |
| soc-LiveJournal1 | 358,331 | 4.569e-02 | 0.9489 | 95 |

A NumPy simulation of the GraphMat update that leaves vertices without in-edges at their initial value 0.3 reproduces every number above; updating every vertex instead gives an L1 distance below 1e-7 on all six graphs.

## Main result: GraphMat against our code (ms per iteration; ratio = GraphMat time / ours; T = 16 on the lab machine, 4 on the cloud machines)

| Machine, T | Graph | GraphMat, 1 thread | Our serial (ratio) | GraphMat, T threads | Our best at T (variant, ratio) |
|---|---:|---:|---:|---:|---:|
| Intel Core i7-14700, 16 | email-Enron | 1.88 | 0.309 (6.07×) | 0.510 | 0.075 (dynamic, 6.80×) |
| Intel Core i7-14700, 16 | rmat-20 | 67.5 | 24.1 (2.80×) | 7.93 | 2.92 (dynamic, 2.72×) |
| Intel Core i7-14700, 16 | soc-LiveJournal1 | 370 | 117 (3.16×) | 38.4 | 17.6 (combined, 2.18×) |
| AMD EPYC 9V74, 4 | email-Enron | 2.76 | 0.467 (5.92×) | 1.24 | 0.147 (combined, 8.41×) |
| AMD EPYC 9V74, 4 | rmat-20 | 101 | 35.2 (2.86×) | 45.3 | 10.5 (ell_scalar, 4.32×) |
| AMD EPYC 9V74, 4 | soc-LiveJournal1 | 541 | 219 (2.46×) | 228 | 77.7 (dynamic, 2.94×) |
| Intel Xeon 8370C, 4 | email-Enron | 3.43 | 0.587 (5.84×) | 2.02 | 0.227 (dynamic, 8.89×) |
| Intel Xeon 8370C, 4 | rmat-20 | 126 | 47.9 (2.63×) | 62.2 | 27.2 (ell_scalar, 2.29×) |
| Intel Xeon 8370C, 4 | soc-LiveJournal1 | 710 | 227 (3.13×) | 310 | 101 (dynamic, 3.07×) |

## Lab machine: median ms per iteration by thread count

| Graph | Code | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| email-Enron | GraphMat | 1.88 | 1.23 | 0.710 | 0.478 | 0.510 |
|  | serial | 0.309 |  |  |  |  |
|  | static | 0.311 | 0.213 | 0.144 | 0.104 | 0.100 |
|  | dynamic | 0.334 | 0.184 | 0.104 | 0.066 | 0.075 |
|  | ell_scalar | 0.135 | 0.114 | 0.096 | 0.089 | 0.097 |
|  | simd | 0.123 | 0.107 | 0.087 | 0.081 | 0.092 |
|  | combined | 0.124 | 0.106 | 0.073 | 0.058 | 0.140 |
| rmat-20 | GraphMat | 67.48 | 37.74 | 20.80 | 11.10 | 7.93 |
|  | serial | 24.08 |  |  |  |  |
|  | static | 24.02 | 14.07 | 6.86 | 3.92 | 4.31 |
|  | dynamic | 27.49 | 13.28 | 6.79 | 3.86 | 2.92 |
|  | ell_scalar | 21.98 | 11.51 | 6.04 | 3.48 | 4.54 |
|  | simd | 21.03 | 11.05 | 6.17 | 3.14 | 4.84 |
|  | combined | 23.15 | 10.71 | 6.05 | 3.13 | 3.17 |
| soc-LiveJournal1 | GraphMat | 369.83 | 199.79 | 100.11 | 48.59 | 38.42 |
|  | serial | 116.94 |  |  |  |  |
|  | static | 123.19 | 111.54 | 68.67 | 47.72 | 34.22 |
|  | dynamic | 137.14 | 66.03 | 39.75 | 22.40 | 18.17 |
|  | ell_scalar | 101.96 | 84.08 | 60.44 | 39.49 | 29.58 |
|  | simd | 96.02 | 78.80 | 55.77 | 37.86 | 27.79 |
|  | combined | 97.90 | 53.67 | 29.63 | 18.22 | 17.64 |

## Cloud machines: GraphMat time / variant time at the same thread count T

| Machine | Graph | Threads | static | dynamic | ell_scalar | simd | combined |
|---|---:|---:|---:|---:|---:|---:|---:|
| AMD EPYC 9V74 | email-Enron | 1 | 5.78 | 5.87 | 11.61 | 9.43 | 9.73 |
|  |  | 4 | 3.67 | 7.54 | 7.11 | 4.62 | 8.41 |
|  | rmat-20 | 1 | 2.59 | 2.61 | 3.14 | 3.25 | 2.70 |
|  |  | 4 | 3.63 | 3.86 | 4.32 | 3.83 | 3.96 |
|  | soc-LiveJournal1 | 1 | 2.61 | 2.54 | 2.66 | 2.37 | 2.46 |
|  |  | 4 | 1.54 | 2.94 | 1.68 | 1.61 | 2.53 |
| Intel Xeon 8370C | email-Enron | 1 | 5.90 | 5.90 | 11.82 | 3.79 | 3.79 |
|  |  | 4 | 5.50 | 8.89 | 8.86 | 2.65 | 5.77 |
|  | rmat-20 | 1 | 2.53 | 2.55 | 2.98 | 2.24 | 2.21 |
|  |  | 4 | 2.07 | 2.04 | 2.29 | 2.07 | 2.06 |
|  | soc-LiveJournal1 | 1 | 3.07 | 3.04 | 3.18 | 2.59 | 2.55 |
|  |  | 4 | 1.64 | 3.07 | 1.64 | 1.44 | 2.29 |

## Lab machine: speedup at 8 and 16 threads (GraphMat over its own 1-thread time, ours over our serial code)

| Code | email-Enron, 8 | email-Enron, 16 | rmat-20, 8 | rmat-20, 16 | soc-LiveJournal1, 8 | soc-LiveJournal1, 16 |
|---|---:|---:|---:|---:|---:|---:|
| GraphMat (over its own 1-thread time) | 3.93 | 3.68 | 6.08 | 8.51 | 7.61 | 9.63 |
| static | 2.97 | 3.09 | 6.14 | 5.58 | 2.45 | 3.42 |
| dynamic | 4.68 | 4.12 | 6.23 | 8.25 | 5.22 | 6.44 |
| ell_scalar | 3.47 | 3.19 | 6.92 | 5.31 | 2.96 | 3.95 |
| simd | 3.81 | 3.36 | 7.66 | 4.98 | 3.09 | 4.21 |
| combined | 5.33 | 2.21 | 7.69 | 7.59 | 6.42 | 6.63 |

## Ablation, load balancing: static time / dynamic time

| Machine, threads | email-Enron | rmat-20 | soc-LiveJournal1 |
|---|---:|---:|---:|
| Lab, 2 | 1.16 | 1.06 | 1.69 |
| Lab, 4 | 1.38 | 1.01 | 1.73 |
| Lab, 8 | 1.58 | 1.01 | 2.13 |
| Lab, 16 | 1.33 | 1.48 | 1.88 |
| AMD, 2 | 1.30 | 0.99 | 1.68 |
| AMD, 4 | 2.05 | 1.06 | 1.90 |
| Xeon, 2 | 1.32 | 1.02 | 1.73 |
| Xeon, 4 | 1.62 | 0.98 | 1.87 |

## Static-schedule imbalance: edges in the heaviest block / mean, by thread count

| Graph | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| email-Enron | 1.667 | 2.802 | 4.342 | 6.507 |
| rmat-20 | 1.008 | 1.028 | 1.058 | 1.070 |
| soc-LiveJournal1 | 1.692 | 2.516 | 3.317 | 4.094 |

## Ablation on the lab machine: layout, vector instructions, end to end

| Graph | Threads | static ÷ ell_scalar | ell_scalar ÷ simd | serial ÷ combined |
|---|---:|---:|---:|---:|
| email-Enron | 1 | 2.30 | 1.10 | 2.49 |
|  | 2 | 1.87 | 1.07 | 2.92 |
|  | 4 | 1.50 | 1.10 | 4.23 |
|  | 8 | 1.17 | 1.10 | 5.33 |
|  | 16 | 1.03 | 1.05 | 2.21 |
| rmat-20 | 1 | 1.09 | 1.05 | 1.04 |
|  | 2 | 1.22 | 1.04 | 2.25 |
|  | 4 | 1.14 | 0.98 | 3.98 |
|  | 8 | 1.13 | 1.11 | 7.69 |
|  | 16 | 0.95 | 0.94 | 7.59 |
| soc-LiveJournal1 | 1 | 1.21 | 1.06 | 1.19 |
|  | 2 | 1.33 | 1.07 | 2.18 |
|  | 4 | 1.14 | 1.08 | 3.95 |
|  | 8 | 1.21 | 1.04 | 6.42 |
|  | 16 | 1.16 | 1.06 | 6.63 |

## Ablation, vector instructions by machine: ell_scalar time / simd time, 1 thread

| Machine | email-Enron | rmat-20 | soc-LiveJournal1 |
|---|---:|---:|---:|
| Intel Core i7-14700 | 1.10 | 1.05 | 1.06 |
| AMD EPYC 9V74 | 0.81 | 1.04 | 0.89 |
| Intel Xeon 8370C | 0.32 | 0.75 | 0.81 |

## Hardware counters: lab machine, soc-LiveJournal1, millions of events per iteration

| Code | Threads | Instr. | Cycles | IPC | Cache misses | Stall cycles | L3-miss stalls |
|---|---:|---:|---:|---:|---:|---:|---:|
| GraphMat | 1 | 5579.7 | 1961.6 | 2.85 | 5.4 | 380.3 | 26.9 |
| static | 1 | 500.3 | 562.4 | 0.89 | 12.0 | 317.6 | 239.7 |
| simd | 1 | 250.0 | 507.8 | 0.49 | 12.2 | 350.9 | 267.7 |
| combined | 1 | 250.0 | 507.5 | 0.49 | 12.3 | 349.2 | 268.8 |
| GraphMat | 16 | 6800.7 | 2571.9 | 2.64 | 21.2 | 488.0 | 94.7 |
| static | 16 | 501.9 | 1015.1 | 0.49 | 11.5 | 470.3 | 428.2 |
| simd | 16 | 251.7 | 1024.8 | 0.25 | 11.8 | 467.5 | 438.1 |
| combined | 16 | 251.8 | 1117.1 | 0.23 | 11.1 | 474.9 | 451.6 |

Per edge: about 81 instructions for GraphMat, 7 for the CSR loop, 4 for the SIMD kernel. The contribution vector is 37 MiB; the L3 cache is 33 MiB.

## Provisional roofline: lab machine, soc-LiveJournal1

| Code | Threads | FLOP/byte | GFLOP/s | DRAM GB/s | Share of 89.6 GB/s |
|---|---:|---:|---:|---:|---:|
| GraphMat | 1 | 0.271 | 0.25 | 0.9 | 1% |
| GraphMat | 16 | 0.069 | 2.43 | 35.3 | 39% |
| static | 1 | 0.121 | 0.76 | 6.2 | 7% |
| static | 16 | 0.127 | 2.72 | 21.5 | 24% |
| simd | 1 | 0.119 | 0.97 | 8.1 | 9% |
| simd | 16 | 0.123 | 3.36 | 27.2 | 30% |
| combined | 1 | 0.118 | 0.95 | 8.1 | 9% |
| combined | 16 | 0.131 | 5.29 | 40.4 | 45% |

93.2 M floating-point operations per iteration (one add per edge, five operations per vertex). Traffic from memory is estimated as last-level cache misses x 64 bytes. The bandwidth roof of 89.6 GB/s is the theoretical maximum of dual-channel DDR5-5600 and was not measured; the peak-compute roofs (86 GFLOP/s at 1 thread, 960 at 16) are theoretical.

## Timing spread

Range between the fastest and slowest of the 10 runs, as a share of the median: lab median 9%, 90th percentile 37%, largest 128% (ell_scalar, rmat-20, 8 threads); AMD median 7%, 90th percentile 17%, largest 93% (dynamic, email-Enron, 4 threads); Xeon median 4%, 90th percentile 10%, largest 22%.

## Observations

- Our code is faster than GraphMat on every machine, graph and thread count: serial against 1-thread GraphMat 2.5 to 6.1x; fastest variant at equal threads 2.2 to 15.3x.
- GraphMat scales better: 8.51x (rmat-20) and 9.63x (soc-LiveJournal1) at 16 threads against 8.25x and 6.63x for our best variants.
- Dynamic scheduling is the largest gain among our variants on the real graphs (up to 2.13x); on rmat-20 it matters only at 16 threads, where efficiency cores take part.
- The sliced ELLPACK layout helps at one thread on every machine (up to 2.30x); the AVX2 gather gains 5 to 10% on the lab machine and loses on the Xeon (0.32 to 0.81).
- GraphMat executes 11 times the instructions of our CSR loop at an IPC of 2.85 and loses about a ninth as many cycles to L3 misses; our kernels are bound by memory latency.
- Negative results: SIMD does not pay on two of three machines; combined is slower at 16 threads than at 8 on email-Enron; static variants get slower from 8 to 16 threads on rmat-20.
