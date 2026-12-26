#!/bin/sh
# Add fixed order 2 to the same complete reference and freshly calibrated budgets.
set -eu
: "${MODEL:?export MODEL first}"
out=${1:?usage: sh solution/fixed.sh RESULTS [THREADS]}
out=$(cd "$out" && pwd)
threads=${2:-8}
ref="$out/reference.json"
for k in 2 4; do
    stem="$out/fixed2-${k}S"
    test ! -e "${stem}.json" && test ! -e "${stem}-phases.json" || exit 1
    budget=$(python3 -B -c 'import json,sys
a,b = (json.load(open(p)) for p in sys.argv[1:])
assert a["sha256"] == b["sha256"] and b["summary"]["verified"] and a["summary"]["n"] == 48
print(b["summary"]["budget"])' "$ref" "$out/on-${k}S.json")
    echo "$(date -Is) $stem"
    F10_SAFETY=auto F10_BRANCH=full F10_PLAIN=0 F10_OPT=full F10_DISABLE=none F10_ABLATE=none F10_MODE=fixed2 \
        AIOT_PROFILE="${stem}-phases.json" python3 -B framework/check.py \
        framework/dev.jsonl "${stem}.json" "$MODEL" "$threads" "$budget" on --ref "$ref"
done
