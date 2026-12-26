#!/bin/sh
# The standard table is pair 1 (off, on). Alternate order for pairs 2 and 3.
set -eu
: "${MODEL:?export MODEL first}"
out=${1:?usage: sh solution/reverse.sh RESULTS [THREADS]}
threads=${2:-8}
out=$(cd "$out" && pwd)
model=$(realpath "$MODEL")
size=$(python3 -B - "$out" <<'PY'
from pathlib import Path
import sys
from solution.analyze import experiment_size, load

root = Path(sys.argv[1])
print(experiment_size(root, load(root / "reference.json")))
PY
)
# A previous run (even a partial one) must not be overwritten.
mkdir "$out/reverse" "$out/pair-3"
export F10_OPT=full F10_DISABLE=none F10_ABLATE=none F10_MODE=variable F10_SAFETY=auto F10_BRANCH=full F10_PLAIN=0
for pair in reverse pair-3; do
    modes="on off"
    if [ "$pair" = pair-3 ]; then modes="off on"; fi
    for k in 2 4; do
        for mode in $modes; do
            stem="$out/$pair/$mode-${k}S"
            echo "$(date -Is) $stem"
            AIOT_PROFILE="${stem}-phases.json" python3 -B framework/check.py \
                framework/dev.jsonl "${stem}.json" "$model" "$threads" "$((k * size))" \
                "$mode" --ref "$out/reference.json"
        done
    done
done
