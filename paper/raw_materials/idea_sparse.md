# Idea: what a graph framework costs on a simple kernel

## Problem

GraphMat (Sundaram et al., PVLDB 2015) maps vertex programs onto a generalized sparse matrix-vector multiply (SpMV). Its paper reports that it runs within about 1.2x of hand-written native code, scales 13 to 15x on 24 cores, and beats other frameworks because it executes fewer instructions and has fewer memory stalls. Its code is public. We test those claims on the simplest algorithm it supports, PageRank, on current processors, and ask where the remaining cost comes from.

## Method

We wrote PageRank as a generalized SpMV from the description in the GraphMat paper, in C++17 with OpenMP, as a pull over the CSR of the transposed adjacency matrix: every vertex reads its in-neighbours and writes only its own entry, so no variant needs atomics. One iteration is four parallel loops: dangling-mass reduction, contribution vector (SEND_MESSAGE), the SpMV, and the L1 change. Only the SpMV is changed by the variants.

Six variants, each differing from an earlier one in one respect:

- serial: CSR, scalar, one thread.
- static: CSR, scalar, OpenMP static schedule.
- dynamic: CSR, scalar, rows split into K*T blocks (K = 32, T threads) under a dynamic schedule, the remedy GraphMat itself uses for skewed graphs.
- ell_scalar: sliced ELLPACK layout (SELL-4-sigma, sigma = 16,384), scalar kernel, static schedule. Control for the vector instructions.
- simd: same layout, AVX2 kernel that fetches four contributions per step with one vgatherdpd.
- combined: simd kernel with the dynamic schedule.

Ranks are double precision, damping 0.85; dangling mass is redistributed uniformly. All variants are checked against NetworkX and against the serial result.

## Baseline

GraphMat's own PageRank and Degree vertex programs, unchanged, run through its runtime by a short driver that fixes the edges (our loader), the damping (alpha = 1 - d), the iteration count (20) and the timed region (iteration loop only).

GraphMat's ranks differ from ours on most graphs. We show analytically that the two updates have the same normalized fixed point, and trace the difference to one runtime rule: APPLY runs only on vertices that receive a message, so a vertex without in-edges keeps its initial value 0.3. A NumPy simulation of that rule reproduces the measured differences on six graphs.

## Evaluation

Three machines (Intel Core i7-14700 with 8 P-cores and 12 E-cores, up to 16 threads; AMD EPYC 9V74 and Intel Xeon Platinum 8370C cloud VMs, up to 4 threads) and three graphs (email-Enron, soc-LiveJournal1, rmat-20). Time per iteration, speedups, an ablation by ratios between variants, hardware counters from perf on soc-LiveJournal1, and a provisional roofline.

## Claims the paper should make

1. GraphMat computes our PageRank except for one runtime rule; its time per iteration is a fair baseline.
2. Hand-written code is 2.2 to 15.3x faster than GraphMat at equal thread counts; the plain serial loop is 2.5 to 6.1x faster than single-threaded GraphMat.
3. GraphMat executes about 11 times the instructions of our CSR loop but loses about a ninth as many cycles to L3 misses, so it scales better than our code.
4. Among our optimizations dynamic scheduling matters most on real graphs, the layout helps mainly at low thread counts, and AVX2 gathers gain little or lose because the kernel is bound by memory latency.

## Limits to state

Cloud machines are shared 2-core VMs. The lab processor is hybrid, so 16-thread points mix graph skew with core types. Counters come from one graph on one machine. GraphMat was built with g++, not the Intel compiler. Only PageRank was studied. The roofline's bandwidth roof is a theoretical figure, not a measurement.
