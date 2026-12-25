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
                print("This CPU backend failed the short-batch regression", file=sys.stderr)
                raise SystemExit(3)
            if 2 <= n <= DRAFT + 1:
                # Reject input 1 or 2. The guard is restored over a dirty state,
                # then the true correction is included in the replay.
                cpu.restore(snap, p)
                wrong = ids[:-1]
                wrong[-1] = int(wrong[-1] == 0)
                wrong.extend([first] * (3-len(wrong)))
                preds = cpu.predict_many(wrong, p)
                if preds[n-2] != ids[n-1]:
                    print("unexpected prediction before the injected mismatch", file=sys.stderr)
                    raise SystemExit(3)
                cpu.restore(snap, p)
                nxt = cpu.feed(ids[:-1], p)
                if nxt != ids[-1] or state != cpu.save(cpu.size()):
                    print("fused recovery diverged from serial state", file=sys.stderr)
                    raise SystemExit(3)
                print("rejection", n-1, "next_token_equal", True, "state_equal", True)
    finally:
        cpu.close()


if __name__ == "__main__":
    main()
