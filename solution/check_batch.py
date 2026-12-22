"""Optional integration test for the current backend. Uses no precomputed answers."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "framework"), str(ROOT)]
from runtime import CPU
from solution.transitions import DRAFT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--row", type=int, default=5, help="zero-based line of dev.jsonl")
    parser.add_argument("--probe", type=int, default=5)
    args = parser.parse_args()
    row = json.loads((ROOT/"framework/dev.jsonl").read_bytes().splitlines()[args.row])
    cpu = CPU(os.environ["MODEL"], args.threads)
    try:
        a, b = cpu.encode(row["prefix"], True), cpu.encode(row["suffix"], False)
        cpu.feed(a, 0)
        first = cpu.feed(b, len(a))
        p = len(a)+len(b)
        pending = cpu.feed([first], p)
        p += 1
        snap = cpu.save(cpu.size())
        for n in range(1, max(args.probe, DRAFT+1)+1):
            cpu.clear()
            cpu.restore(snap, p)
            ids = [pending]
            for j in range(n):
                ids.append(cpu.feed([ids[-1]], p+j))
            state = cpu.save(cpu.size())
            cpu.clear()
            cpu.restore(snap, p)
            preds = cpu.predict_many(ids[:-1], p)
            match = preds == tuple(ids[1:])
            same_state = state == cpu.save(cpu.size())
            print("inputs", n, "predictions_equal", match, "state_equal", same_state)
            if n <= DRAFT+1 and not (match and same_state):
                raise SystemExit("This CPU backend failed the short-batch regression")
    finally:
        cpu.close()


if __name__ == "__main__":
    main()
