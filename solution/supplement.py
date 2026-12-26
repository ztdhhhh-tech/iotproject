"""Independent size-controlled stress traces. Not part of dev.jsonl scoring."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

if __package__:
    from .analyze import aggregate, check, experiment_size, export, load, read_run, skip_v5
else:
    from analyze import aggregate, check, experiment_size, export, load, read_run, skip_v5

BASIC = ("off", "v5", "serial", "on")
SUITES = {
    "long-AABABA": ((2, 4), ("off", "v5", "on", "serial", "audit", "half", "no-gain")),
    "long-AAABBA": ((2,), BASIC),
    "long-AABBCC": ((2,), BASIC),
    "AAABAA": ((2,), BASIC),
    "AAABBA": ((2,), BASIC),
    "AAABBB": ((2,), BASIC),
    "variants": ((4,), ("off", "v5", "on", "serial", "audit", "no-gain")),
    "repeat": ((2, 4), ("off", "v5", "on", "serial")),
    "late": ((2, 4), ("off", "v5", "on", "serial", "half")),
    "warm-late": ((2,), ("off", "v5", "on", "half", "serial")),
}


def change(match):
    field, number = match.groups()
    if field == "工单":
        start, mod, offset = 10000, 90000, 35081
    elif field == "设备" or "device" in field:
        start, mod, offset = 100, 900, 317
    else:
        start, mod, offset = 1, 4, 2
    return field + str(start + (int(number)-start+offset) % mod)


def inputs(name):
    trace = Path(__file__).resolve().parents[1] / "framework" / "dev.jsonl"
    base = [json.loads(x) for x in trace.read_bytes().splitlines()]
    if name == "variants":
        rows = [dict(r) for task in (3, 5, 7, 1) for r in base if r["task"] == task]
        for r in rows:
            for field in ("prefix", "suffix"):
                r[field] = re.sub(r'(工单|设备|"device":|通道|"channel":)([0-9]+)', change, r[field])
    elif name == "repeat":
        # The first turn starts with an empty history. Successive requests
        # deliberately reuse the text so V6 can propose from confirmed IDs.
        rows = [dict(base[1], turn=i+1) for i in range(6)]
    elif name == "warm-late":
        # Two shorter real queries warm the pool without preloading any answers.
        # Their prefix plus one long sibling still fits at 2S with the pool.
        late = [json.loads(line) for line in inputs("late").splitlines()[:4]]
        rows = [dict(row, task=1, turn=i+1, scenario="warm late split AABA")
                for i, row in enumerate([base[0], base[0], *late])]
    elif name == "late":
        # Keep the original V4 late-split diagnostic byte-for-byte.
        a = base[5]["prefix"]
        b = a.replace("复核值55", "复核值54")
        check(a != b, "late split input changed")
        rows = [dict(base[5], task=1, turn=i+1, scenario="late split AABABA",
                     prefix=a if ch == "A" else b) for i, ch in enumerate("AABABA")]
    elif name.startswith("long-"):
        # Reproduce the previous independent pressure inputs byte-for-byte.
        seq = name[5:]
        ids = {"A": 5, "B": 41, "C": 17}
        rows = [dict(base[ids[ch]], task=1, turn=i+1, scenario=seq+" diagnostic")
                for i,ch in enumerate(seq)]
    else:
        rows = [dict(base[0 if ch == "A" else 12], task=1, turn=i+1,
                     scenario="prefix pressure " + name) for i,ch in enumerate(name)]
    for i,r in enumerate(rows):
        r["id"] = r["wave"] = i
    return "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode()


def jobs(name, skip_v5=False):
    sizes, modes = SUITES[name]
    for k in sizes:
        for mode in (modes if k == 2 or len(sizes) == 1 else reversed(modes)):
            if not (skip_v5 and mode == "v5"):
                yield 1, k, mode
        if name == "long-AABABA" or (name == "late" and k == 2):
            for rep in (2, 3):
                for mode in (("v5", "on") if (rep+k//2)%2 == 0 else ("on", "v5")):
                    if not (skip_v5 and mode == "v5"):
                        yield rep, k, mode


def location(src, rep):
    return src if rep == 1 else src / f"pair-{rep}"


def audit(folder, size):
    totals, detail = [], []
    skip = bool(skip_v5(folder.parent))
    for name in SUITES:
        src = folder / name
        data = inputs(name)
        ref = load(src / "reference.json")
        check((src / "input.jsonl").read_bytes() == data and
              hashlib.sha256(data).hexdigest() == ref["sha256"], name)
        check(ref["summary"]["budget"] == 0 and ref["summary"]["n"] == len(data.splitlines()), name)
        for rep, k, mode in jobs(name, skip):
            seq = read_run(location(src, rep), ref, mode, k, size=size)
            totals.append(dict(pair=rep, **aggregate(seq, name)))
            detail.extend(dict(suite=name, pair=rep, **r) for r in seq)
    export(folder / "groups.csv", totals)
    export(folder / "turns.csv", detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    root = args.out.resolve()
    size = experiment_size(root, load(root / "reference.json"))
    model = Path(os.environ["MODEL"]).resolve(strict=True)
    skip = bool(skip_v5(root))
    if not skip and not os.environ.get("F10_V5_RUNNER"):
        parser.error("use reproduce.sh to prepare the original V5 control")
    folder = root / "extra"
    folder.mkdir()
    for name in SUITES:
        src = folder / name
        src.mkdir()
        trace = src / "input.jsonl"
        trace.write_bytes(inputs(name))
        for rep, k, mode in [(1, 0, "reference"), *jobs(name, skip)]:
            dest = location(src, rep)
            dest.mkdir(exist_ok=True)
            print(datetime.now().isoformat(), name, rep, k, mode, flush=True)
            is_ref = mode == "reference"
            label = mode if is_ref else f"{mode}-{k}S"
            env = dict(os.environ, F10_MODE="variable", F10_OPT="full", F10_ABLATE="none",
                       F10_BRANCH="half" if mode == "half" else "full", F10_PLAIN="0",
                       F10_SAFETY=mode if mode in ("serial", "audit") else "auto",
                       F10_DISABLE="gain" if mode == "no-gain" else "none")
            env.pop("AIOT_PROFILE", None)
            runner = "./framework/starter/runner" if is_ref else "./framework/runner"
            if mode == "v5":
                runner = env["F10_V5_RUNNER"]
            cmd = [sys.executable, "-B", "framework/check.py", trace, dest / (label+".json"),
                   model, str(args.threads), str(0 if is_ref else k*size),
                   "off" if is_ref or mode == "off" else "on", "--runner", runner]
            if not is_ref:
                cmd.extend(["--ref", src / "reference.json"])
                env["AIOT_PROFILE"] = str(dest / (label+"-phases.json"))
            subprocess.run(cmd, env=env, check=True)
    audit(folder, size)


if __name__ == "__main__":
    main()
