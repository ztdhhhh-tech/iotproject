"""Audit all controls and export per-turn, per-group and per-order F10 measurements."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


MODES = ("off", "starter", "fixed2", "v3", "old-cache", "old-gain", "no-gain", "on")
V3_SUMS = ("gain_trials", "gain_skips", "shortened", "shadow_checked", "shadow_hits",
           "protected", "hot_switch", "revisit", "protection_skips", "corroborated",
           "recent_pairs", "extensions", "truncated", "predicted_steps")


def check(test, msg):
    if not test:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return a / b if b else None


def experiment_size(root, reference, expected=None):
    """With framework --size the reference is run in off mode and largest is zero."""
    budget = load(root / "on-2S.json")["summary"]["budget"]
    check(type(budget) is int and budget > 0 and budget % 2 == 0,
          "on-2S budget must be a positive even integer")
    size = budget // 2
    measured = reference["summary"]["largest"]
    check(type(measured) is int and measured >= 0 and measured in (0, size),
          "on-2S budget differs from reference calibration")
    if expected is not None:
        check(expected == size, f"expected S={expected}, actual S={size}")
    return size


def read_run(root, reference, mode, k, *, size=None):
    label = f"{mode}-{k}S"
    result = load(root / f"{label}.json")
    info, records = result["summary"], result["records"]
    if size is None:
        size = experiment_size(root, reference)
    limit = k * size
    check(info["verified"] and result["sha256"] == reference["sha256"], label)
    check(type(info["budget"]) is int and info["budget"] == limit
          and 0 <= info["peak"] <= limit, f"budget {label} in {root}")
    check(info["n"] == reference["summary"]["n"]
          and info["task_count"] == reference["summary"]["task_count"] and info["batch_size"] == 1
          and not info["gap_ms"], f"workload {label}")
    check(len(records) == info["n"] and list(records) == list(reference["records"]),
          f"order {label}")
    peaks = [r["peak"] for r in records.values()]
    check(0 <= peaks[0] and peaks == sorted(peaks) and peaks[-1] == info["peak"],
          f"peak {label}")
    phases = [] if mode == "starter" else load(root / f"{label}-phases.json")
    if mode != "starter":
        check([str(p["id"]) for p in phases] == list(records), f"phases {label}")
    seq = []
    for idx, (key, rec) in enumerate(records.items()):
        original = reference["records"][key]
        check(all(rec[x] == original[x] for x in ("tokens", "task", "turn", "scenario")),
              f"reference mismatch {label} id={key}")
        row = dict(budget=f"{k}S", mode=mode, id=int(key), task=rec["task"], turn=rec["turn"],
                   scenario=rec["scenario"], tokens=len(rec["tokens"]), reused=rec["reused"],
                   peak=rec["peak"], elapsed_ms=rec["elapsed_ms"], ttft_ms=rec["ttft_ms"],
                   tail_ms=rec["last_token_ms"]-rec["ttft_ms"])
        if phases:
            phase = phases[idx]
            row.update({f: v for f, v in phase.items() if f.endswith("_ns")})
            m = phase["metrics"]
            if mode != "off":
                check(m["history"] == idx and m["generated"] == row["tokens"]
                      and m["fixed"] == (2 if mode == "fixed2" else 0), f"mode {label}")
                check(m["accepted"] + m["rejected"] == m["proposed"]
                      and m["rejected"] == m["discarded"] + m["mismatches"]
                      and 1 + m["accepted"] + m["bonuses"] + m["mismatches"]
                      + m["serial_steps"] + m.get("recovery_outputs", 0) == row["tokens"], f"accounting {label} {key}")
                check(m["retained"] <= row["peak"] and m["live_bytes"] <= m["table_bytes"]
                      and m["table_bytes"] <= m["retained"], f"storage {label} {key}")
                for field in ("proposed", "accepted"):
                    check(sum(m[f"{field}_{j}"] for j in range(1, 5)) == m[field],
                          f"order counts {label} {key}")
                    if mode == "fixed2":
                        check(m[f"{field}_2"] == m[field], f"fixed order {label} {key}")
                if "opt" in m:
                    expected = "full"
                    if "disabled" in m:
                        setting = "gain" if mode == "no-gain" else "none"
                        if "ablate" in m:
                            expected_opt = {"v3":"both", "old-cache":"cache",
                                            "old-gain":"decision"}.get(mode, "none")
                            check(m["ablate"] == expected_opt and
                                  m["admission"] == (mode not in ("v3","old-cache")) and
                                  m["adaptive"] == (mode not in ("v3","old-gain","no-gain")),
                                  f"incorrect V4 control {label} {key}")
                            for field in ("accepted","proposed","batches","mismatches","verify_ns",
                                          "guard_save_ns","recovery_ns"):
                                check(sum(met[field] for met in m["by_source"].values()) == m[field],
                                      f"source total {field} {label} {key}")
                            for met in m["by_source"].values():
                                check(met["opportunities"] == met["batches"]+met["budget"]+met["skips"],
                                      f"source opportunities {label} {key}")
                        else:
                            check(mode == "v3", f"unexpected V3 control {label} {key}")
                        check(m["disabled"] == setting, f"wrong ablation {label} {key}")
                        check(m["gain_trials"] == m["batches"] + m["budget_skips"] + m["gain_skips"]
                              and m["protection_skips"] <= m["budget_skips"]
                              and m["shadow_hits"] <= m["shadow_checked"]
                              and m["verify1_calls"] + m["verify2_calls"] == m["batches"]
                              and m["recover0_calls"] + m["recover1_calls"] == m["restores"]
                              and m["verify1_ns"] + m["verify2_ns"] == m["verify_ns"]
                              and m["reuse_ns"] + m["allocate_ns"] == m["guard_save_ns"],
                              f"decision accounting {label} {key}")
                        if setting in ("position", "all"):
                            check(not (m["position_bytes"] or m["recent_pairs"] or m["extensions"]),
                                  f"position active {label}")
                        if setting in ("protect", "all"):
                            check(not m["protected"], f"protection active {label}")
                        if setting in ("gain", "all"):
                            check(not (m["gain_bytes"] or m["gain_skips"] or m["shortened"]),
                                  f"gain active {label}")
                    else:
                        raise ValueError(f"not a V3/V4 runner {label}")
                    check(m["opt"] == expected, f"option {label} {key}")
                    check(m["buffer_allocs"] + m["buffer_hits"] == m["batches"]
                          and m["restores"] + m["terminal_rejects"] == m["mismatches"]
                          and m["recovery_outputs"] == (m["restores"] if expected == "full" else 0)
                          and m["guard_restore_ns"] + m["recovery_feed_ns"] == m["recovery_ns"]
                          and m["buffer_bytes"] + m["prefix_bytes"] + m["table_bytes"] + m.get("gain_bytes", 0) == m["retained"],
                          f"rollback accounting {label} {key}")
                else:
                    raise ValueError(f"missing metrics {label}")
                row.update({k:v for k,v in m.items() if k != "by_source"})
        seq.append(row)
    return seq


def aggregate(seq, name):
    def total(k):
        return sum(r[k] for r in seq)
    def col(k):
        return [r[k] for r in seq]
    n = len(seq)
    count, ms = total("tokens"), total("elapsed_ms")
    times = [sum(r["elapsed_ms"] for r in seq if r["task"] == task) for task in set(col("task"))]
    row = dict(budget=seq[0]["budget"], mode=seq[0]["mode"], group=name, rounds=n,
               tokens=count, total_s=ms/1000, task_p50_s=statistics.median(times)/1000,
               task_max_s=max(times)/1000, ttft_p95_ms=sorted(col("ttft_ms"))[math.ceil(.95*n)-1],
               tpot_ms=ratio(total("tail_ms"), count-n), tokens_s=1000*count/ms,
               peak_bytes=max(col("peak")), reused=total("reused"))
    if "decode_ns" in seq[0]:
        for field in ("prefill", "decode", "restore", "save", "clear", "lookup", "tokenize"):
            row[field + "_ms"] = total(field+"_ns")/1e6
        row["decode_per_output_ms"] = row["decode_ms"]/count
    if "proposed" in seq[0]:
        for field in ("proposed", "accepted", "rejected", "mismatches", "discarded",
                      "batches", "backoffs", "bonuses", "guard_evictions", "budget_skips",
                      "replay_tokens", "evicted", "expired", "misses", "serial_steps"):
            row[field] = total(field)
        row.update(acceptance=ratio(total("accepted"), total("proposed")),
                   coverage=total("accepted")/count, active_turns=sum(x > 0 for x in col("proposed")),
                   entries_start=seq[0]["entries_before"], entries_end=seq[-1]["entries"],
                   entries_mean=statistics.mean(col("entries")), entries_max=max(col("entries")),
                   table_bytes=max(col("table_bytes")), guard_peak_bytes=max(col("guard_peak")))
        for field in ("draft", "verify", "guard_save", "recovery", "serial", "update"):
            row[field+"_ms"] = total(field+"_ns")/1e6
        if "opt" in seq[0]:
            for field in ("weak_first", "unconfirmed", "buffer_allocs", "buffer_hits",
                          "buffer_drops", "prefix_reclaims", "allocated_bytes", "written_bytes",
                          "restores", "terminal_rejects", "recovery_outputs"):
                row[field] = total(field)
            row["buffer_peak_bytes"] = max(col("buffer_bytes"))
            for field in ("guard_restore", "recovery_feed", "skip"):
                row[field+"_ms"] = total(field+"_ns")/1e6
        if "disabled" in seq[0]:
            for key in V3_SUMS:
                row[key] = total(key)
            row["decision_ms"] = total("decision_ns")/1e6
            row["position_bytes"] = max(col("position_bytes"))
            row["gain_bytes"] = max(col("gain_bytes"))
        if "ablate" in seq[0]:
            for field in ("early_switch","grace","reclaimed_bytes"):
                row[field] = total(field)
            row["max_guard_shortfall"] = max(col("guard_shortfall"))
    return row


def groups(seq):
    yield "all", seq
    yield "first_request", seq[:1]
    yield "later_requests", seq[1:]
    yield "first_ticket", seq[:6]
    yield "later_tickets", seq[6:]
    yield "turn_1", [r for r in seq if r["turn"] == 1]
    yield "turn_2_to_6", [r for r in seq if r["turn"] > 1]
    # ID groups are for offline reporting only. Runner code never reads these labels.
    yield "F10", [r for r in seq if r["task"] in (1, 3, 5, 7)]
    for i in range(1, 9):
        yield f"task_{i}", [r for r in seq if r["task"] == i]
    for label in dict.fromkeys(r["scenario"] for r in seq):
        yield label, [r for r in seq if r["scenario"] == label]


def paired_rows(root, reference, size, standard):
    """Keep supplementary turns separate so the standard totals never double-count."""
    reverse = root / "reverse"
    if not reverse.exists():
        return []
    for mode in ("on", "off"):
        for tail in (".json", "-phases.json"):
            path = reverse / f"{mode}-2S{tail}"
            check(path.is_file(), f"incomplete reverse pair: missing {path}")
    pairs = [aggregate(standard[mode], "standard") for mode in ("on", "off")]
    for mode in ("on", "off"):
        # Use the parent's reference and budget even when the supplementary
        # files agree with each other but belong to another experiment.
        seq = read_run(reverse, reference, mode, 2, size=size)
        pairs.append(aggregate(seq, "reverse"))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--size", type=int, help="optional expected S in bytes (cross-check only)")
    args = ap.parse_args()
    root = args.results
    ref = load(root / "reference.json")
    data = Path(__file__).resolve().parents[1] / "framework" / "dev.jsonl"
    check(hashlib.sha256(data.read_bytes()).hexdigest() == ref["sha256"], "input hash")
    check(ref["summary"]["budget"] == 0 and ref["summary"]["n"] == 48 and ref["summary"]["task_count"] == 8, "reference")
    size = experiment_size(root, ref, args.size)
    print(f"S={size} B, 2S={2*size} B, 4S={4*size} B")
    turns, stats, orders, sources = [], [], [], []
    standard = {}
    for k in (2, 4):
        controls = {}
        for mode in MODES:
            seq = read_run(root, ref, mode, k, size=size)
            if k == 2 and mode in ("on", "off"):
                standard[mode] = seq
            turns.extend(seq)
            if "ablate" in seq[0]:
                for item in load(root / f"{mode}-{k}S-phases.json"):
                    for source, metrics in item["metrics"]["by_source"].items():
                        sources.append(dict(capacity=f"{k}S",mode=mode,id=item["id"],
                                            source=source, **metrics))
            for group, rows in groups(seq):
                row = aggregate(rows, group)
                if mode == "off":
                    controls[group] = row
                base = controls[group]
                row["speedup_vs_off"] = base["total_s"] / row["total_s"]
                if "decode_ms" in row:
                    row["decode_speedup"] = ratio(base["decode_ms"], row["decode_ms"])
                stats.append(row)
                if group == "all":
                    print(k, mode, "verified", "total_s", round(row["total_s"], 3),
                          "accepted/proposed", row.get("accepted"), row.get("proposed"))
                if "proposed" in row:
                    for j in range(1, 5):
                        n = sum(r[f"proposed_{j}"] for r in rows)
                        a = sum(r[f"accepted_{j}"] for r in rows)
                        orders.append(dict(budget=f"{k}S", mode=mode, group=group, order=j,
                                           proposed=n, accepted=a, acceptance=ratio(a, n)))
    pairs = paired_rows(root, ref, size, standard)
    export(root / "sources.csv", sources)
    export(root / "turns.csv", turns)
    export(root / "groups.csv", stats)
    export(root / "orders.csv", orders)
    if (root / "extra").is_dir():
        if __package__:
            from .supplement import audit
        else:
            from supplement import audit
        audit(root / "extra", size)
    if pairs:
        export(root / "paired-2S.csv", pairs)
        for on, off in zip(pairs[::2], pairs[1::2]):
            print(f'2S {on["group"]}: off/on = {off["total_s"] / on["total_s"]:.4f}x')
    else:
        print("No reverse/ directory. Skipped paired-2S.csv.")


if __name__ == "__main__":
    main()
