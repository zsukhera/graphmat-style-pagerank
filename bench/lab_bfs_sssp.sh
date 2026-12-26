#!/usr/bin/env bash
# lab_bfs_sssp.sh — everything the benchmark machine has to run for BFS and SSSP.
#
# Run it once, with nothing else running on the machine (about three hours):
#     bench/lab_bfs_sssp.sh 2>&1 | tee lab_bfs_sssp.log
# then commit the new files in results/machines/<MACHINE>/ and the log. The
# PageRank files in that folder are not touched.
#
# For each of bfs and sssp, in order:
#   1. which binaries contain gather instructions (the ell_scalar controls
#      must show 0)                                   -> gather-<algo>.txt
#   2. every variant against NetworkX and serial      -> tests-<algo>.txt
#   3. GraphMat's distances against ours, on every benchmark graph
#                                                     -> graphmat_check-<algo>.txt
#   4. benchmarks against GraphMat at 1-16 threads    -> benchmarks-<algo>.txt, .csv
#   5. speedup plots                                  -> speedup-<algo>-<graph>.png
#   6. hardware counters on soc-LiveJournal1          -> perf-<algo>.csv
# A failed test or a distance mismatch stops the script: there is no point in
# timing wrong code. Step 6 is skipped with a message if perf cannot read the
# counters (it needs kernel.perf_event_paranoid <= 1); nothing else depends on it.
#
# Needs what the PageRank runs needed: ./setup.sh done (the venv), MPICH and
# Boost serialization for GraphMat, bc, and the three graphs, which are
# downloaded or generated here if data/ does not have them yet.
#
# Environment overrides:
#   MACHINE=lab-i7-14700   results go to results/machines/<MACHINE>/
#   THREADS, REPEATS       passed to run_bench.sh (default: 1 2 4 8 16, 10 runs)
#   PERF_THREADS="1 16"    thread counts for the hardware counters
#   EVENTS=...             perf events; the default is the list used for PageRank
#   OMP_PLACES, OMP_PROC_BIND   default cores / close, as in the PageRank runs

set -euo pipefail
cd "$(dirname "$0")/.."

export MACHINE=${MACHINE:-lab-i7-14700}
export OMP_PLACES=${OMP_PLACES:-cores} OMP_PROC_BIND=${OMP_PROC_BIND:-close}
PERF_THREADS=${PERF_THREADS:-1 16}
EVENTS=${EVENTS:-instructions,cycles,cache-references,cache-misses,cycle_activity.stalls_total,cycle_activity.stalls_l3_miss}
OUT=results/machines/$MACHINE
GRAPHS="data/email-Enron.txt data/rmat-20.txt data/soc-LiveJournal1.txt"
PYTHON=.venv/bin/python

mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "=== build ($(git rev-parse --short HEAD), $(g++ --version | head -1))"
make
make graphmat
make data data-rmat data-large
echo "=== load before the runs: $(cat /proc/loadavg)"

for algo in bfs sssp; do
    echo "=== $algo: gather instructions per binary"
    for b in bin/${algo}_*; do
        printf '%-22s %s\n' "$(basename "$b")" "$(objdump -d "$b" | grep -c gather || true)"
    done | tee "$OUT/gather-$algo.txt"

    echo "=== $algo: tests"
    ALGOS=$algo tests/run_dist_tests.sh | tee "$OUT/tests-$algo.txt" | tail -3

    echo "=== $algo: GraphMat's distances against ours"
    for g in $GRAPHS; do
        echo "== $g"
        "bin/graphmat/${algo}_graphmat" "$g" -t 8 -o "$TMP/gm.txt" | grep -E '^(source|iterations|reached)'
        "bin/${algo}_serial"            "$g"      -o "$TMP/se.txt" | grep -E '^iterations'
        $PYTHON tests/check_dist.py --ref "$TMP/se.txt" --dist "$TMP/gm.txt"
    done 2>&1 | tee "$OUT/graphmat_check-$algo.txt"

    echo "=== $algo: benchmarks"
    ALGO=$algo OUT_DIR=$OUT bench/run_bench.sh $GRAPHS

    echo "=== $algo: plots"
    $PYTHON tools/plot_bench.py "$OUT/benchmarks-$algo.csv" -o "$OUT"

    echo "=== $algo: hardware counters"
    # Fewer traversals per measurement for sssp: one takes much longer.
    lo=10; hi=60
    [ "$algo" = sssp ] && { lo=2; hi=12; }
    ALGO=$algo OUT_DIR=$OUT THREADS=$PERF_THREADS EVENTS=$EVENTS ITERS_LO=$lo ITERS_HI=$hi \
        VARIANTS="graphmat/${algo}_graphmat $(cd bin && echo ${algo}_*)" \
        bench/run_perf.sh data/soc-LiveJournal1.txt \
        || echo "=== $algo: hardware counters NOT collected (see the message above); the rest is complete"
done

echo "=== load after the runs: $(cat /proc/loadavg)"
echo "=== done: results are in $OUT"
