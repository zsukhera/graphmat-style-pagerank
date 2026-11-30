# Implementation plan: GraphMat as the baseline

The baseline is now the paper's own implementation, GraphMat, instead of our serial code. Every variant is compared with GraphMat at the same thread count, on at least two machines. Proposal: `SecG_B_7/GraphMat_Proposal_Paper7.pdf`.

## Why GraphMat, and how it relates to our code

GraphMat is public: [github.com/narayanan2004/GraphMat](https://github.com/narayanan2004/GraphMat), BSD 3-clause, last commit `a892c36` (2023). The proposal assumed it was not fully published; it is. Its `src/PageRank.cpp` is the PageRank the paper evaluates, so it is the natural baseline: our six variants re-implement that program as a generalized SPMV, and the comparison shows how close a from-scratch version gets to the authors' code and which of our optimizations make the difference.

To make the comparison like for like, `baseline/pagerank_graphmat.cpp` runs GraphMat's own `PageRank` and `Degree` programs, copied unchanged, through GraphMat's runtime, with four things fixed to match our variants:

| | GraphMat as published | Our baseline run | Our variants |
|---|---|---|---|
| Graph | its own `.mtx` converter (drops self-loops) | our loader: duplicates removed, self-loops kept | same |
| Damping | alpha = 0.3 (d = 0.7) | alpha = 1 − d = 0.15 | d = 0.85 |
| Iterations | until every vertex changes < 1e-5 | exactly `-i` (20 in benchmarks) | exactly `-i` |
| Timing | whole run, printed by `PageRank.cpp` | the PageRank run only, median of `-r` repeats | same |

Two differences stay, because they are GraphMat's design: it computes in `float`, and it does not redistribute the rank of dangling vertices. Its ranks therefore cannot match ours to 1e-6; `tools/compare_ranks.py` checks that the order of the vertices agrees (Spearman correlation ≥ 0.99, top-100 overlap ≥ 90%). On a graph without dangling vertices the two computations are the same up to float rounding.

## Done (not yet run on Linux)

- `baseline/pagerank_graphmat.cpp`: the baseline. It checks on every run that GraphMat's degree program finds the same out-degree for every vertex as our loader, which catches a reversed edge direction.
- `make graphmat`: clones GraphMat at the pinned commit into `third_party/` (git-ignored) and builds `bin/graphmat/pagerank_graphmat` with GraphMat's own g++ flags. Needs `mpich` and `libboost-serialization-dev`.
- `bench/run_bench.sh`: uses GraphMat as the baseline once it is built, times it at every thread count, and reports `speedup` (over GraphMat at 1 thread) and `vs base` (over GraphMat at the same thread count). `MACHINE` labels the run; `OUT_DIR=results/machines/<name>` keeps machines apart.
- `tools/compare_ranks.py` (rank agreement) and `tools/compare_machines.py` (GraphMat against our fastest variant, per machine).
- `tools/plot_bench.py` labels the axis with the baseline it finds in the CSV.

What was verified here, on Windows with MinGW only: the driver passes a full GCC 16 syntax check against GraphMat's real headers (with stub MPI and Boost headers, so it was not linked or run); `run_bench.sh` was run end to end with a stand-in baseline; the two Python tools were run on real rank files and CSVs. GraphMat itself has never been built or run. That is step 1.

## Steps

### 1. Build and check the baseline (any Linux machine; WSL2 is fine)

```bash
sudo apt install mpich libboost-serialization-dev
git pull && make && make graphmat
for g in tests/tiny.txt tests/rmat-10.txt data/email-Enron.txt; do
  bin/graphmat/pagerank_graphmat "$g" -t 4 -o /tmp/gm.txt | tail -3
  bin/pagerank_serial            "$g"      -o /tmp/se.txt > /dev/null
  python tools/compare_ranks.py /tmp/gm.txt /tmp/se.txt
done
bin/graphmat/pagerank_graphmat data/email-Enron.txt -t 4 -i 20 -e 0 -r 5   # time/iter must be printed
```

- If the build fails inside GraphMat's headers, try `make graphmat MPICXX="mpicxx -fpermissive"` before changing anything; GraphMat was written for the Intel compiler and GCC of 2017. Record any change in the driver's header comment.
- If the degree check fails, the edge direction is reversed: swap `src` and `dst` in the driver's edge list.
- `compare_ranks.py` must pass on every graph. Write its output into `results/graphmat_check.txt`.

### 2. Machines

Run on at least two machines, ideally one per member. Native Linux is best; WSL2 is acceptable for timing (not for `perf`).

| Machine | Who | Notes |
|---|---|---|
| Lab: Intel Core i7-14700, 8 P + 12 E cores | Zain | Already used for the serial-baseline results; pin with `OMP_PLACES=cores OMP_PROC_BIND=close` |
| Second machine | Mehdi or Zaid | Any x86-64 Linux with AVX2; record `lscpu` |
| Third machine (optional) | Mehdi or Zaid | Ideally a different core count or vendor |

On each machine:

```bash
export OMP_PLACES=cores OMP_PROC_BIND=close
make data data-rmat            # and make data-large if the machine has >= 16 GB RAM
MACHINE=<name> OUT_DIR=results/machines/<name> bench/run_bench.sh
```

- Use thread counts up to the number of physical cores (`THREADS="1 2 4 8"` on an 8-core machine); the script flags oversubscribed counts.
- The machine must be idle; on the lab machine use `results/logs/scripts/wait_idle.sh` as before.
- Commit `results/machines/<name>/benchmarks.txt` and `.csv`.

### 3. Profile GraphMat (lab machine, native Linux)

```bash
VARIANTS="graphmat/pagerank_graphmat pagerank_static pagerank_simd pagerank_combined" \
EVENTS="instructions,cycles,cache-references,cache-misses,cycle_activity.stalls_total,cycle_activity.stalls_l3_miss" \
  bench/run_perf.sh data/soc-LiveJournal1.txt
```

This answers the paper's own claim directly: does GraphMat execute fewer instructions and stall less than our variants?

### 4. Tables and plots

```bash
python tools/compare_machines.py results/machines/*/benchmarks.csv > results/machines/summary.txt
for m in results/machines/*/; do python tools/plot_bench.py "$m/benchmarks.csv" -o "$m"; done
```

### 5. Documents

Rewrite around the new baseline, keeping what still holds:

- Report and paper: the baseline section becomes GraphMat (what it is, how it is run, the four settings matched above, the two differences kept); results report each variant against GraphMat at the same thread count, per machine; the `perf` comparison includes GraphMat; correctness adds the `compare_ranks.py` check. The ablation ratios (load balancing, layout, SIMD) stay as they are.
- The proposal said no GraphMat code is used. The report must now say that the baseline uses GraphMat's code, under its licence, and that our variants do not.
- Slides: results slide shows our variants against GraphMat per machine.
- README: replace the results section and the note at its top, and tick the roadmap.
- Rebuild the submission ZIP (`PDC_B_Group07.zip`). It must not include `third_party/`; the README tells the reader to run `make graphmat`.

## Risks

- **GraphMat may not build with a 2026 compiler.** It targets icpc and the GCC of its CI (Ubuntu 14.04). The syntax check passed with GCC 16, but linking, MPI and Boost were stubbed. If it cannot be built, an Ubuntu 20.04 container with GCC 9 is the fallback.
- **GraphMat may be faster than our variants.** That is a valid result: it is the authors' tuned code. The report then explains where the gap comes from, with the `perf` numbers.
- **Memory on small machines.** GraphMat builds its own DCSC copy of the graph (plus its transpose) next to ours; `soc-LiveJournal1` may not fit in 8 GB. Use `email-Enron` and `rmat-20` there.
- **WSL2 timings** are fine for comparisons on the same machine but carry virtualization overhead; say so when quoting them.

## Reference for the ELLPACK layout

M. Kreutzer, G. Hager, G. Wellein, H. Fehske, A. R. Bishop, "A Unified Sparse Matrix Data Format for Efficient General Sparse Matrix-Vector Multiplication on Modern Processors with Wide SIMD Units," SIAM J. Sci. Comput. 36(5), 2014. Format description only; no code is reused.
