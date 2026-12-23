#!/bin/sh
# Same reference, input and capacities for fixed order, pooled-only and V1.
set -eu
: "${MODEL:?export MODEL first}"
out=${1:?usage: sh solution/controls.sh RESULTS [THREADS]}
out=$(cd "$out" && pwd)
MODEL=$(realpath "$MODEL")
export MODEL
threads=${2:-8}
ref="$out/reference.json"
test -f "$out/summary.md"
test -f "$ref"
export F10_OPT=full
sh solution/fixed.sh "$out" "$threads"
for mode in pool v1; do
    runner=./framework/runner
    opt=pool
    if [ "$mode" = v1 ]; then
        runner=${F10_V1_RUNNER:-./framework/runner}
        opt=legacy
    fi
    test -x "$runner"
    for k in 2 4; do
        stem="$out/$mode-${k}S"
        test ! -e "${stem}.json" && test ! -e "${stem}-phases.json" || exit 1
        budget=$(python3 -c 'import json,sys
a,b=(json.load(open(p)) for p in sys.argv[1:])
assert a["sha256"]==b["sha256"] and b["summary"]["verified"] and a["summary"]["n"]==48
print(b["summary"]["budget"])' "$ref" "$out/on-${k}S.json")
        echo "$stem $runner"
        F10_MODE=variable F10_OPT="$opt" AIOT_PROFILE="${stem}-phases.json" \
            python3 framework/check.py framework/dev.jsonl "${stem}.json" "$MODEL" \
            "$threads" "$budget" on --ref "$ref" --runner "$runner"
    done
done
