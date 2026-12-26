#!/usr/bin/env bash
# run_dist_tests.sh — correctness harness for every BFS and SSSP variant in bin/.
#
# For each algorithm and test graph:
#   1. the serial variant's distances are checked against NetworkX (graphs
#      small enough for NetworkX), and
#   2. every other variant is run at each thread count and must give exactly
#      the serial distances. Distances are integers, so "the same" means
#      equal at every vertex, not within a tolerance.
# Together these check every variant against NetworkX without running
# NetworkX once per variant.
#
# Graphs: tests/*.txt, plus data/email-Enron.txt and
# data/soc-LiveJournal1.txt when they have been downloaded. LiveJournal is
# too big for NetworkX, so it only gets the check against serial.
#
# Sources: the default one (the vertex with the most out-edges) on every
# graph. The bundled tests/*.txt graphs are also run from their last vertex
# id, which in tiny.txt and edge_cases.txt has no out-edges, so the traversal
# must stop at once with only the source reached.
#
# Thread counts: 1, 3 and 16, as in run_tests.sh.
#
# Usage:  tests/run_dist_tests.sh
# Environment overrides:
#   ALGOS="bfs"       algorithms      (default: bfs sssp)
#   THREADS="1 2 4"   thread counts   (default: 1 3 16)
# Usually run via `make test`, which builds first.

set -uo pipefail

cd "$(dirname "$0")/.."

ALGOS=${ALGOS:-"bfs sssp"}
THREADS=${THREADS:-"1 3 16"}

# Use the project's venv if it exists (setup.sh creates it).
PYTHON=python3
[ -x .venv/bin/python ] && PYTHON=.venv/bin/python
if ! "$PYTHON" -c "import networkx" 2>/dev/null; then
    echo "error: networkx not found; run ./setup.sh or: pip install -r requirements.txt" >&2
    exit 2
fi

# Graphs to test, with whether NetworkX should check them and whether they
# also get the run from the last vertex id.
GRAPHS=()
NX_CHECK=()
LAST_SRC=()
for gr in tests/*.txt; do GRAPHS+=("$gr"); NX_CHECK+=(1); LAST_SRC+=(1); done
[ -f data/email-Enron.txt ]      && { GRAPHS+=(data/email-Enron.txt);      NX_CHECK+=(1); LAST_SRC+=(0); }
[ -f data/soc-LiveJournal1.txt ] && { GRAPHS+=(data/soc-LiveJournal1.txt); NX_CHECK+=(0); LAST_SRC+=(0); }

# Distance files go in a temporary directory, removed on exit.
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

pass=0
fail=0

# Prints one result line and updates the counters.
report() {  # report <status> <variant> <threads> <graph> <check> <details>
    printf '%-4s  %-18s t=%-3s %-32s %-8s %s\n' "$1" "$2" "$3" "$4" "$5" "$6"
    if [ "$1" = PASS ]; then pass=$((pass + 1)); else fail=$((fail + 1)); fi
}

for algo in $ALGOS; do
    SERIAL=bin/${algo}_serial
    if [ ! -x "$SERIAL" ]; then
        echo "error: $SERIAL not built; run make" >&2
        exit 2
    fi

    for i in "${!GRAPHS[@]}"; do
        graph=${GRAPHS[$i]}
        gname=$(basename "$graph")

        # "" = the driver's default source.
        sources=("")
        if [ "${LAST_SRC[$i]}" = 1 ]; then
            n=$("$SERIAL" "$graph" 2>/dev/null | awk '/^vertices:/ {print $2}')
            sources+=("$((n - 1))")
        fi

        for src in "${sources[@]}"; do
            sarg=""
            label=$gname
            if [ -n "$src" ]; then sarg="-s $src"; label="$gname s=$src"; fi

            # Serial output is the reference for the other variants.
            ref="$OUT/serial"
            "$SERIAL" "$graph" $sarg -o "$ref" >/dev/null 2>"$OUT/err"
            rc=$?
            if [ $rc -ne 0 ]; then
                report FAIL "${algo}_serial" 1 "$label" run "exit $rc: $(head -1 "$OUT/err")"
                continue
            fi

            # Check 1: serial against NetworkX.
            if [ "${NX_CHECK[$i]}" = 1 ]; then
                if res=$("$PYTHON" tests/check_dist.py --algo "$algo" --graph "$graph" --dist "$ref" 2>&1)
                then status=PASS; else status=FAIL; fi
                report "$status" "${algo}_serial" 1 "$label" networkx "${res#* }"
            fi

            # Check 2: every other variant against serial.
            for variant in bin/${algo}_*; do
                [ -f "$variant" ] && [ -x "$variant" ] && [ "$variant" != "$SERIAL" ] || continue
                vname=$(basename "$variant")
                for t in $THREADS; do
                    # Run the variant; a crash or non-zero exit is a failure.
                    "$variant" "$graph" -t "$t" $sarg -o "$OUT/dist" >/dev/null 2>"$OUT/err"
                    rc=$?
                    if [ $rc -ne 0 ]; then
                        report FAIL "$vname" "$t" "$label" run "exit $rc: $(head -1 "$OUT/err")"
                        continue
                    fi
                    if res=$("$PYTHON" tests/check_dist.py --ref "$ref" --dist "$OUT/dist" 2>&1)
                    then status=PASS; else status=FAIL; fi
                    report "$status" "$vname" "$t" "$label" serial "${res#* }"
                done
            done
        done
    done
done

echo
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
