"""Same-backend regression. Run at repository root after python3 framework --build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from analyze import check, export, load, read_run


def trace():
    raw = Path("framework/dev.jsonl").read_bytes().splitlines(keepends=True)
    repeated = dict(json.loads(raw[1]), id=2, wave=2, turn=3)
    return b"".join(raw[:2]) + (json.dumps(repeated, ensure_ascii=False)+"\n").encode()


def audit(folder, size):
    data = trace()
    ref = load(folder / "reference.json")
    check((folder / "input.jsonl").read_bytes() == data and
          ref["sha256"] == hashlib.sha256(data).hexdigest() and
          ref["summary"]["budget"] == 0 and ref["summary"]["n"] == 3, "reference")
    rows = []
    for k in (2, 4):
        turns = read_run(folder, ref, "on", k, size=size)
        for turn in turns:
            rows.append({field: turn[field] for field in (
                "budget", "id", "tokens", "reused", "backend_state", "probe_widths",
                "probe_failures", "probe_reason", "proposed", "accepted", "rejected",
                "scalar_batches", "batches", "batch_errors", "peak")})
        print(f"{k}S matched C++: {sum(t['tokens'] for t in turns)} tokens, "
              f"state={turns[-1]['backend_state']}, "
              f"probes={[t['probe_reason'] for t in turns if t['probe_calls']]}, "
              f"accepted={sum(t['accepted'] for t in turns)}")
        if not any(t["proposed"] for t in turns):
            print("No real draft was proposed on these inputs; check the longer repeat suite.")
    export(folder / "portability.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, required=True, help="S in bytes from the full development set")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    folder = args.out.resolve()
    if min(args.size, args.threads) <= 0:
        p.error("size and threads must be positive")
    if not args.audit_only:
        if not args.model or not Path(args.model).is_file():
            p.error("provide --model or MODEL")
        model = Path(args.model).resolve()
        folder.mkdir(parents=True, exist_ok=False)
        path = folder / "input.jsonl"
        path.write_bytes(trace())
        ref = folder / "reference.json"
        for k in (0, 2, 4):
            settings = dict(os.environ, F10_MODE="variable", F10_OPT="full",
                            F10_SAFETY="auto", F10_DISABLE="none", F10_ABLATE="none")
            settings.pop("AIOT_PROFILE", None)
            out = folder / f"on-{k}S.json" if k else ref
            cmd = [sys.executable, "-B", "framework/check.py", path, out,
                   model, str(args.threads), str(args.size*k), "on" if k else "off"]
            if k:
                cmd.extend(["--ref", ref])
                settings["AIOT_PROFILE"] = str(folder / f"on-{k}S-phases.json")
            else:
                cmd.extend(["--runner", "./framework/starter/runner"])
            subprocess.run(cmd, env=settings, check=True)
    audit(folder, args.size)


if __name__ == "__main__":
    main()
