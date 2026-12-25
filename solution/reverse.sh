#!/bin/sh
# Run the supplementary 2S pair in reverse order against the original reference.
set -eu
: "${MODEL:?export MODEL first}"
out=${1:?usage: sh solution/reverse.sh RESULTS [THREADS]}
threads=${2:-8}
out=$(cd "$out" && pwd)
model=$(realpath "$MODEL")
budget=$(python3 - "$out" <<'PY'
from pathlib import Path
import sys
from solution.analyze import experiment_size, load

root = Path(sys.argv[1])
size = experiment_size(root, load(root / "reference.json"))
print(2 * size)
PY
)
# A previous run (even a partial one) must not be overwritten.
mkdir "$out/reverse"
for mode in on off; do
    stem="$out/reverse/$mode-2S"
    F10_OPT=full F10_DISABLE=none F10_ABLATE=none F10_MODE=variable AIOT_PROFILE="${stem}-phases.json" \
        python3 framework/check.py framework/dev.jsonl "${stem}.json" \
        "$model" "$threads" "$budget" "$mode" --ref "$out/reference.json"
done
