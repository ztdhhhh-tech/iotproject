#!/bin/sh
# From the repository root. Each invocation creates a fresh, self-contained run.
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
export MODEL F10_MODE=variable F10_OPT=full F10_DISABLE=none F10_ABLATE=none F10_SAFETY=auto F10_BRANCH=full F10_PLAIN=0
unset AIOT_PROFILE F10_V5_RUNNER

run_cpu() {
    if [ -n "${CPU_SET:-}" ]; then
        taskset -c "$CPU_SET" "$@"
    else
        "$@"
    fi
}

mkdir -p build results
work=$(mktemp -d "$PWD/results/f10-v6-XXXXXXXX")
out="$work/full"
echo "Results: $out"
stage=setup
progress() {
    stage=$1
    printf '%s %s\n' "$(date -Is)" "$stage" | tee -a "$work/run-log.txt"
}
finish() {
    status=$?
    if [ "$status" -ne 0 ]; then
        printf '%s FAILED (%s) %s, results in %s\n' "$(date -Is)" "$status" "$stage" "$work" \
            | tee -a "$work/run-log.txt" >&2
    fi
}
trap finish 0

progress "Verify $(uname -m), threads=$threads, cores=${CPU_SET:-default}, model=$(basename "$MODEL")"
python3 framework --verify
progress "Quick check"
# The quick run builds the CPU backend. Only the full experiment calibrates S.
run_cpu python3 framework --quick --threads "$threads" --out "$work/quick"
progress "Short-batch regression"
rev=061c156a9813869444e2b9287670d487ed846092
skip=
status=0
run_cpu python3 -B solution/check_batch.py --threads "$threads" --probe 3 >"$work/state-regression.txt" || status=$?
cat "$work/state-regression.txt"
case "$status" in
    0) ;;
    3) progress "Bare short-batch test failed. Both versions must still match their C++ reference." ;;
    *) exit "$status" ;;
esac

if [ -e .git ] && git cat-file -e "$rev^{commit}" 2>/dev/null; then
    progress "Build V5 $rev"
    v5=$(mktemp -d "$PWD/build/f10-v5-XXXXXXXX")
    git archive --output="$v5/source.tar" "$rev"
    tar -xf "$v5/source.tar" -C "$v5"
    if [ -z "${LLAMA_SRC:-}" ] && [ -z "${LLAMA_LIB:-}" ]; then
        backend=$(python3 -B framework/backend.py)
        LLAMA_SRC="$backend/source"
        LLAMA_LIB="$backend/compiled/bin"
    fi
    export LLAMA_SRC LLAMA_LIB
    (cd "$v5" && python3 framework --build)
    export F10_V5_RUNNER="$v5/framework/runner"

    # Test the actual V5 runner on the same quick inputs and reference.
    # The quick budget is never used for full runs or pressure traces.
    progress "V5 quick check"
    quick_budget=$(python3 -B - "$work/quick" <<'PY'
from pathlib import Path
import json
import sys
q = Path(sys.argv[1])
lines = Path("framework/dev.jsonl").read_bytes().splitlines(keepends=True)
(q / "input.jsonl").write_bytes(b"".join(line for line in lines if json.loads(line)["task"] == 1))
print(json.loads((q / "on-2S.json").read_bytes())["summary"]["budget"])
PY
)
    if ! run_cpu python3 -B framework/check.py "$work/quick/input.jsonl" "$work/quick/v5-2S.json" \
        "$MODEL" "$threads" "$quick_budget" on --ref "$work/quick/reference.json" --runner "$F10_V5_RUNNER"; then
        echo "V5 quick comparison failed. No unchecked V5 results will be reported." >&2
        exit 1
    fi
else
    skip="V5 $rev skipped because its Git history is unavailable."
    progress "$skip"
fi

progress "Standard 2S and 4S"
run_cpu python3 framework --threads "$threads" --out "$out" "$@"
if [ -n "$skip" ]; then
    printf '%s\n' "$skip" >"$out/skip-v5.txt"
else
    printf '%s\n' "$rev" >"$out/v5-source.txt"
fi
progress "Controls and ablations"
run_cpu sh solution/controls.sh "$out" "$threads"
progress "Paired repetitions"
run_cpu sh solution/reverse.sh "$out" "$threads"
progress "Stress traces"
run_cpu python3 -B solution/supplement.py "$out" --threads "$threads"
progress "Audit"
python3 -B solution/analyze.py "$out" "$@"
progress "Verified results in $out"
