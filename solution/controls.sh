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
export MODEL F10_OPT=full F10_MODE=variable F10_DISABLE=none F10_ABLATE=none F10_SAFETY=auto F10_BRANCH=full F10_PLAIN=0
if [ ! -s "$out/skip-v5.txt" ]; then
    : "${F10_V5_RUNNER:?use reproduce.sh to prepare the original V5 control}"
    test -x "$F10_V5_RUNNER"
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
    modes="v5 serial audit half no-gain plain2 plainvar"
    if [ "$k" = 4 ]; then modes="plainvar plain2 no-gain half audit serial v5"; fi
    for mode in $modes; do
        runner=./framework/runner
        disabled=none
        safety=auto
        branch=full
        order=variable
        plain=0
        case "$mode" in
            v5)
                if [ -s "$out/skip-v5.txt" ]; then continue; fi
                runner=$F10_V5_RUNNER ;;
            serial|audit) safety=$mode ;;
            half) branch=half ;;
            no-gain) disabled=gain ;;
            plain2) order=fixed2; plain=1 ;;
            plainvar) plain=1 ;;
        esac
        stem="$out/$mode-${k}S"
        test ! -e "${stem}.json" && test ! -e "${stem}-phases.json" || exit 1
        echo "$(date -Is) $stem $runner"
        F10_SAFETY="$safety" F10_DISABLE="$disabled" F10_BRANCH="$branch" \
            F10_MODE="$order" F10_PLAIN="$plain" AIOT_PROFILE="${stem}-phases.json" \
            python3 -B framework/check.py framework/dev.jsonl "${stem}.json" "$MODEL" \
            "$threads" "$budget" on --ref "$ref" --runner "$runner" || {
                echo "Reference comparison failed for $mode at ${k}S" >&2
                exit 1
            }
    done
done
