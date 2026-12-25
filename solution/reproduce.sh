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
export MODEL F10_MODE=variable F10_OPT=full F10_DISABLE=none F10_ABLATE=none F10_SAFETY=auto
unset AIOT_PROFILE F10_V4_RUNNER

run_cpu() {
    if [ -n "${CPU_SET:-}" ]; then
        taskset -c "$CPU_SET" "$@"
    else
        "$@"
    fi
}

mkdir -p build results
work=$(mktemp -d "$PWD/results/f10-v5-XXXXXXXX")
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
rev=22b28ee6065661f150993325e2834a85bab33f04
skip=
if run_cpu python3 -B solution/check_batch.py --threads "$threads" --probe 3 >"$work/state-regression.txt"; then
    cat "$work/state-regression.txt"
else
    status=$?
    cat "$work/state-regression.txt" >&2
    # Only a measured incompatibility permits skipping the unsafe control.
    [ "$status" -eq 3 ] || exit "$status"
    skip="V4 $rev skipped because the short-batch regression failed (exit 3)."
fi

if [ -z "$skip" ]; then
    if [ -e .git ] && git cat-file -e "$rev^{commit}" 2>/dev/null; then
        progress "Build V4 $rev"
        v4=$(mktemp -d "$PWD/build/f10-v4-XXXXXXXX")
        git archive --output="$v4/source.tar" "$rev"
        tar -xf "$v4/source.tar" -C "$v4"
        if [ -z "${LLAMA_SRC:-}" ] && [ -z "${LLAMA_LIB:-}" ]; then
            backend=$(python3 -B framework/backend.py)
            LLAMA_SRC="$backend/source"
            LLAMA_LIB="$backend/compiled/bin"
        fi
        export LLAMA_SRC LLAMA_LIB
        (cd "$v4" && python3 framework --build)
        export F10_V4_RUNNER="$v4/framework/runner"
    else
        skip="V4 $rev skipped because its Git history is unavailable."
    fi
fi
if [ -n "$skip" ]; then progress "$skip"; fi

progress "Standard 2S and 4S"
run_cpu python3 framework --threads "$threads" --out "$out" "$@"
eligible=$(python3 -B - "$out" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
issues = [p["metrics"] for k in (2, 4)
          for p in json.loads((root/f"on-{k}S-phases.json").read_bytes())
          if p["metrics"]["backend_state"] != "ready"]
print("no" if issues else "yes")
PY
)
if [ -z "$skip" ] && [ "$eligible" != yes ]; then
    skip="V4 $rev skipped because a standard V5 request did not qualify the backend."
    progress "$skip"
fi
if [ -n "$skip" ]; then
    printf '%s\n' "$skip" >"$out/skip-v4.txt"
else
    printf '%s\n' "$rev" >"$out/v4-source.txt"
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
