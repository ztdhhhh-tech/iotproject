#!/bin/sh
# Additional controls against identical inputs, reference and calibrated budgets.
set -eu
: "${MODEL:?export MODEL first}"
out=${1:?usage: sh solution/controls.sh RESULTS [THREADS]}
out=$(cd "$out" && pwd)
MODEL=$(realpath "$MODEL")
threads=${2:-8}
ref="$out/reference.json"
test -f "$out/summary.md"
export MODEL F10_OPT=full F10_MODE=variable F10_DISABLE=none F10_ABLATE=none F10_SAFETY=auto
if [ ! -s "$out/skip-v4.txt" ]; then
    : "${F10_V4_RUNNER:?use reproduce.sh to prepare the original V4 control}"
    test -x "$F10_V4_RUNNER"
fi
sh solution/fixed.sh "$out" "$threads"
for k in 2 4; do
    budget=$(python3 -B - "$out" "$k" <<'PY'
from pathlib import Path
from solution.analyze import experiment_size, load
import sys
root = Path(sys.argv[1])
print(int(sys.argv[2]) * experiment_size(root, load(root / "reference.json")))
PY
)
    modes="v4 serial recheck no-gain"
    if [ "$k" = 4 ]; then modes="no-gain recheck serial v4"; fi
    for mode in $modes; do
        runner=./framework/runner
        disabled=none
        safety=auto
        case "$mode" in
            v4)
                if [ -s "$out/skip-v4.txt" ]; then continue; fi
                runner=$F10_V4_RUNNER ;;
            serial|recheck) safety=$mode ;;
            no-gain) disabled=gain ;;
        esac
        stem="$out/$mode-${k}S"
        test ! -e "${stem}.json" && test ! -e "${stem}-phases.json" || exit 1
        echo "$(date -Is) $stem $runner"
        F10_SAFETY="$safety" F10_DISABLE="$disabled" AIOT_PROFILE="${stem}-phases.json" \
            python3 -B framework/check.py framework/dev.jsonl "${stem}.json" "$MODEL" \
            "$threads" "$budget" on --ref "$ref" --runner "$runner"
    done
done
