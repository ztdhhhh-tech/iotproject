"""Additional diagnostics only. They never replace the official workload or its S."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime

if __package__:
    from .analyze import aggregate, check, experiment_size, export, load, read_run
else:
    from analyze import aggregate, check, experiment_size, export, load, read_run

SUITES = {
    "AAABAA": (2, ("off", "v2", "no-protect", "on")),
    "AAABBA": (2, ("on", "no-protect", "v2", "off")),
    "AAABBB": (2, ("off", "v2", "no-protect", "on")),
    "variants": (4, ("v2", "on", "no-position", "no-gain")),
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
    else:
        rows = [dict(base[0 if letter == "A" else 12], task=1, turn=i+1,
                     scenario="prefix pressure " + name) for i, letter in enumerate(name)]
    for i, r in enumerate(rows):
        r["id"] = r["wave"] = i
    return "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode()


def audit(folder, size):
    totals, detail = [], []
    for name, (k, modes) in SUITES.items():
        src = folder / name
        data = inputs(name)
        ref = load(src / "reference.json")
        check((src / "input.jsonl").read_bytes() == data and
              hashlib.sha256(data).hexdigest() == ref["sha256"], name)
        check(ref["summary"]["budget"] == 0 and ref["summary"]["n"] == len(data.splitlines()), name)
        for mode in modes:
            seq = read_run(src, ref, mode, k, size=size)
            totals.append(aggregate(seq, name))
            detail.extend(dict(suite=name, **r) for r in seq)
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
    folder = root / "extra"
    folder.mkdir()
    for name, (k, modes) in SUITES.items():
        src = folder / name
        src.mkdir()
        trace = src / "input.jsonl"
        trace.write_bytes(inputs(name))
        for mode in ("reference", *modes):
            print(datetime.now().isoformat(), name, mode, flush=True)
            is_ref = mode == "reference"
            label = mode if is_ref else f"{mode}-{k}S"
            disabled = "all" if mode == "v2" else mode[3:] if mode.startswith("no-") else "none"
            env = dict(os.environ, F10_MODE="variable", F10_OPT="full", F10_DISABLE=disabled)
            env.pop("AIOT_PROFILE", None)
            runner = "./framework/starter/runner" if is_ref else "./framework/runner"
            if mode == "v2":
                runner = env.get("F10_V2_RUNNER") or runner
            cmd = [sys.executable, "framework/check.py", trace, src / (label+".json"),
                   model, str(args.threads), str(0 if is_ref else k*size),
                   "off" if is_ref or mode == "off" else "on", "--runner", runner]
            if not is_ref:
                cmd.extend(["--ref", src / "reference.json"])
                env["AIOT_PROFILE"] = str(src / (label+"-phases.json"))
            subprocess.run(cmd, env=env, check=True)
    audit(folder, size)


if __name__ == "__main__":
    main()
