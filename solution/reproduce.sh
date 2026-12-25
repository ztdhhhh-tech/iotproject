#!/bin/sh
# Run the full F10 experiment from the repository root. No changes to tracked files.
set -eu
if [ "$#" -ne 0 ]; then
    if [ "$#" -ne 2 ] || [ "$1" != --size ] || ! [ "$2" -gt 0 ] 2>/dev/null; then
        echo 'Usage: sh solution/reproduce.sh [--size POSITIVE_BYTES]' >&2
        exit 2
    fi
fi
if [ -z "${MODEL:-}" ] && [ -f ./.env ]; then
    . ./.env
fi
if [ ! -f "${MODEL:-}" ] || [ ! -r "$MODEL" ]; then
    echo 'Set MODEL to the readable first GGUF shard. See README.md.' >&2
    exit 2
fi
MODEL=$(realpath "$MODEL")
threads=${THREADS:-8}
export MODEL F10_MODE=variable F10_OPT=full F10_DISABLE=none F10_ABLATE=none

run_cpu() {
    if [ -n "${CPU_SET:-}" ]; then
        taskset -c "$CPU_SET" "$@"
    else
        "$@"
    fi
}

mkdir -p build results
work=$(mktemp -d "$PWD/results/f10-v4-XXXXXXXX")
out="$work/full"
echo "Results: $out"
python3 framework --verify
# A quick run also builds the CPU backend. Never use its S for the full set.
run_cpu python3 framework --quick --threads "$threads" --out "$work/quick"
run_cpu python3 -B solution/check_batch.py --threads "$threads" --probe 3

# Export the measured V3 commit and link it against the same CPU libraries.
rev=001091971231525f76944fcf6a0aeaccea95b258
unset F10_V3_RUNNER
if git cat-file -e "$rev^{commit}" 2>/dev/null; then
    v3=$(mktemp -d "$PWD/build/f10-v3-XXXXXXXX")
    git archive "$rev" | tar -xf - -C "$v3"
    if [ -z "${LLAMA_SRC:-}" ] && [ -z "${LLAMA_LIB:-}" ]; then
        backend=$(python3 -B framework/backend.py)
        LLAMA_SRC="$backend/source"
        LLAMA_LIB="$backend/compiled/bin"
    fi
    export LLAMA_SRC LLAMA_LIB
    (cd "$v3" && python3 framework --build)
    export F10_V3_RUNNER="$v3/framework/runner"
    echo "V3: $rev" | tee "$work/v3-source.txt"
else
    echo "V3: V4 ablations-off compatibility mode (no V3 Git history)" | tee "$work/v3-source.txt" >&2
fi

run_cpu python3 framework --threads "$threads" --out "$out" "$@"
run_cpu sh solution/controls.sh "$out" "$threads"
run_cpu sh solution/reverse.sh "$out" "$threads"
run_cpu python3 -B solution/supplement.py "$out" --threads "$threads"
python3 solution/analyze.py "$out" "$@"
echo "Results: $out"
