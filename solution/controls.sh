#!/bin/sh
# Supplement the standard suite. Use the V2 checkout's own executable.
set -eu
: "${MODEL:?export MODEL first}"
out=${1:?usage: sh solution/controls.sh RESULTS [THREADS]}
out=$(cd "$out" && pwd)
MODEL=$(realpath "$MODEL")
threads=${2:-8}
ref="$out/reference.json"
test -f "$out/summary.md"
export F10_OPT=full F10_MODE=variable F10_DISABLE=none
sh solution/fixed.sh "$out" "$threads"
for k in 2 4; do
    budget=$(python3 - "$out" "$k" <<'PY'
from pathlib import Path
from solution.analyze import experiment_size, load
import sys
root = Path(sys.argv[1])
print(int(sys.argv[2]) * experiment_size(root, load(root / "reference.json")))
PY
)
    # Reverse the ablation order for the second capacity.
    modes="v2 no-position no-protect no-gain"
    if [ "$k" = 4 ]; then modes="no-gain no-protect no-position v2"; fi
    for mode in $modes; do
        runner=./framework/runner
        disabled=${mode#no-}
        if [ "$mode" = v2 ]; then
            runner=${F10_V2_RUNNER:-./framework/runner}
            disabled=all
        fi
        test -x "$runner"
        stem="$out/$mode-${k}S"
        test ! -e "${stem}.json" && test ! -e "${stem}-phases.json" || exit 1
        echo "$(date -Is) $stem $runner"
        F10_DISABLE="$disabled" AIOT_PROFILE="${stem}-phases.json" \
            python3 framework/check.py framework/dev.jsonl "${stem}.json" "$MODEL" \
            "$threads" "$budget" on --ref "$ref" --runner "$runner"
    done
done
