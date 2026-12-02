# Implementation plan: GraphMat as the baseline

The baseline is the paper's own implementation, GraphMat, instead of our serial code. Every variant is compared with GraphMat at the same thread count, on more than one machine. Proposal: `SecG_B_7/GraphMat_Proposal_Paper7.pdf`.

## How GraphMat relates to our code

GraphMat is public: [github.com/narayanan2004/GraphMat](https://github.com/narayanan2004/GraphMat), BSD 3-clause, commit `a892c36`. Its `src/PageRank.cpp` is the PageRank the paper evaluates. `baseline/pagerank_graphmat.cpp` runs that program's `PageRank` and `Degree` classes, copied unchanged, through GraphMat's runtime, with four settings matched to our variants:

| | GraphMat as published | Our baseline run | Our variants |
|---|---|---|---|
| Graph | its own `.mtx` converter (drops self-loops) | our loader: duplicates removed, self-loops kept | same |
| Damping | alpha = 0.3 (d = 0.7) | alpha = 1 − d = 0.15 | d = 0.85 |
| Iterations | until every vertex changes < 1e-5 | exactly `-i` (20 in benchmarks) | exactly `-i` |
| Timing | whole run, printed by `PageRank.cpp` | the PageRank run only, median of `-r` repeats | same |

GraphMat's fixed point is a constant multiple of ours, so the normalized ranks would be equal, except for one rule of GraphMat's runtime: it updates only vertices that receive a message, so a vertex with no in-edges keeps its initial value 0.3. On `email-Enron`, which has no such vertex, GraphMat's ranks match ours to L1 = 8e-7. On the other graphs, `tools/graphmat_semantics.py` simulates the rule and reproduces the measured difference to every printed digit (`results/machines/*/graphmat_semantics.txt`). GraphMat also computes in `float`.

## Done

- `make graphmat` fetches and builds GraphMat at the pinned commit; `run_bench.sh` uses it as the baseline when built.
- GitHub Actions (`.github/workflows/graphmat-baseline.yml`) builds and runs everything on two Linux machines: an AMD EPYC 9V74 (GCC 13.3) and an Intel Xeon Platinum 8370C (GCC 11.4), 2 cores and 4 threads each. Results, with tests (98 of 98 on each), rank checks, benchmarks at 1, 2 and 4 threads and plots: `results/machines/gha-ubuntu-24.04/`, `results/machines/gha-ubuntu-22.04/`, `results/machines/summary.txt`.
- Our code is faster than GraphMat on both machines at every thread count: our serial loop 2.5–5.9× at 1 thread, our fastest variant 2.3–11.8× at equal thread counts.
- Report, research paper, slides and README use these results.

The workflow runs on every push to `graphmat-baseline` that changes code. Starting it by hand with `benchmarks` off runs only the build and the rank checks (a few minutes).

## Left: GraphMat on the lab machine

The cloud machines stop at 4 threads and expose no hardware counters. The lab machine (Intel Core i7-14700, 20 cores) gives the 16-thread comparison and GraphMat's `perf` counters, which test the paper's "fewer instructions, fewer stalls" claim against GraphMat itself. Ask Zain for the login; the project folder there is `~/graphmat-style-pagerank`.

```bash
cd ~/graphmat-style-pagerank
git fetch && git checkout graphmat-baseline && git pull
sudo apt install mpich libboost-serialization-dev
make && make graphmat
export OMP_PLACES=cores OMP_PROC_BIND=close
results/logs/scripts/wait_idle.sh
MACHINE=lab-i7-14700 OUT_DIR=results/machines/lab-i7-14700 bench/run_bench.sh

sudo sysctl -w kernel.perf_event_paranoid=1
VARIANTS="graphmat/pagerank_graphmat pagerank_static pagerank_simd pagerank_combined" \
EVENTS="instructions,cycles,cache-references,cache-misses,cycle_activity.stalls_total,cycle_activity.stalls_l3_miss" \
OUT_DIR=results/machines/lab-i7-14700 bench/run_perf.sh data/soc-LiveJournal1.txt
sudo sysctl -w kernel.perf_event_paranoid=4

git add results/machines/lab-i7-14700
git commit -m "Lab machine: benchmarks and perf against GraphMat"
git push
```

Then add the lab results to the report (Section 7.2 and Table 3), the paper (Section VI.A), the slides (slide 5) and the README, and rebuild the submission ZIP.

## Risks

- **GraphMat was built with g++.** Its authors used the Intel compiler with inter-procedural optimization; part of the gap between GraphMat and our code may come from that. Say so wherever the comparison is quoted.
- **Cloud machines are shared virtual machines.** Medians of 10 runs are reported, with the fastest and slowest run next to each.
- **SIMD is machine dependent.** The AVX2 gather gains up to 10% on the lab machine and loses up to 3× on the Intel Xeon cloud machine; the cause on the cloud machine is not known.

## Reference for the ELLPACK layout

M. Kreutzer, G. Hager, G. Wellein, H. Fehske, A. R. Bishop, "A Unified Sparse Matrix Data Format for Efficient General Sparse Matrix-Vector Multiplication on Modern Processors with Wide SIMD Units," SIAM J. Sci. Comput. 36(5), 2014. Format description only; no code is reused.
