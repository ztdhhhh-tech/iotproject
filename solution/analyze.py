"""Audit all controls and export per-turn, per-group and per-order F10 measurements."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


MODES = ("off", "starter", "fixed2", "v5", "serial", "audit", "half", "no-gain", "on",
         "plain2", "plainvar")
V6_COUNTS = ("terminal_batches", "probe_passes", "probe_skips",
             "prefix_restore_errors", "prefix_save_errors", "guard_save_errors",
             "guard_restore_errors", "late_switch", "fork_switch", "tail_retries",
             "scalar_feed_calls", "tail_calls", "witness_missing", "witness_checked",
             "witness_rejected", "witness_matched")
SAFETY_COUNTS = ("probe_calls", "probe_widths", "probe_failures", "batch_errors",
                 "scalar_batches", "scalar_rejections", "recovery_steps")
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


def skip_v5(root):
    """Omitting the original V5 comparison must be visible in both the input and the report."""
    marker = root / "skip-v5.txt"
    if not marker.exists():
        return ""
    reason = marker.read_text(encoding="utf-8").strip()
    check(reason, "skip-v5.txt must give a reason")
    check(not any(root.glob("v5-*.json")), "skip-v5.txt conflicts with V5 records")
    return reason


def check_safety(m, mode, label, previous=None):
    """V5 probes the suffix before decode. V6 probes a real draft during decode."""
    v5 = mode == "v5"
    safety = mode if mode in ("serial", "audit") else "auto"
    check(m.get("safety") == safety and m.get("backend_state") in ("pending", "ready", "serial")
          and isinstance(m.get("probe_reason"), str), f"incorrect safety mode {label}")
    for field in SAFETY_COUNTS + ("probe_ns", "probe_peak", "safety_bytes"):
        check(type(m.get(field)) is int and m[field] >= 0, f"invalid {field} {label}")
    check(m["batch_errors"] <= m["scalar_batches"] <= m["batches"]
          and m["scalar_rejections"] <= m["scalar_batches"], f"scalar accounting {label}")
    if m["probe_failures"] or m["batch_errors"]:
        check(m["backend_state"] == "serial", f"failed backend still enabled {label}")
    if previous == "serial":
        check(m["backend_state"] == "serial" and not m["probe_calls"]
              and not m["batch_errors"], f"serial fallback reopened {label}")
    if m["backend_state"] == "pending" or m["probe_failures"] or previous == "serial":
        check(m["scalar_batches"] == m["batches"], f"unverified batch {label}")
    if v5:
        check("branch_mode" not in m and "terminal_batches" not in m, f"expected original V5 {label}")
        check(m["probe_failures"] <= m["probe_calls"] <= 1 and
              m["probe_widths"] <= 2 * m["probe_calls"], f"V5 probe accounting {label}")
        if m["backend_state"] == "ready" and previous != "ready":
            check(m["probe_widths"] == 2, f"missing V5 qualification {label}")
        return

    check(m.get("branch_mode") == ("half" if mode == "half" else "full")
          and m.get("plain") == int(mode in ("plain2", "plainvar")), f"incorrect V6 control {label}")
    for field in V6_COUNTS + ("scalar_feed_ns", "tail_ns"):
        check(type(m.get(field)) is int and m[field] >= 0, f"invalid {field} {label}")
    check(m["probe_passes"] + m["probe_failures"] <= m["probe_calls"] <= m["scalar_batches"]
          and m["probe_calls"] == m["probe_widths"], f"V6 probe accounting {label}")
    check(m["terminal_batches"] <= 1
          and m["scalar_batches"] + m["terminal_batches"] == m["batches"],
          f"terminal accounting {label}")
    if safety == "serial":
        check(m["backend_state"] == "serial" and not m["probe_calls"]
              and not m["batch_errors"], f"forced serial execution {label}")
    if safety in ("serial", "audit"):
        check(not m["terminal_batches"], f"unexpected terminal batch {label}")
    if m["backend_state"] == "ready" and previous != "ready":
        check(m["probe_passes"] > 0, f"missing decode qualification {label}")
    if m["terminal_batches"]:
        check(m["backend_state"] == "ready", f"terminal batch without qualification {label}")


def check_rollback(m, label):
    check(m["guard_restore_ns"] + m["recovery_feed_ns"] == m["recovery_ns"]
          and m["buffer_bytes"] + m["prefix_bytes"] + m["table_bytes"] + m["gain_bytes"]
          + m["safety_bytes"] == m["retained"], f"rollback accounting {label}")
    if "terminal_batches" in m:
        # V6 commits a completed terminal batch or advances the serial path.
        # Probes and discarded batches can also reserve a guard.
        check(not any(m[key] for key in ("recovery_steps", "replay_tokens", "restores",
                                         "recovery_outputs", "terminal_rejects"))
              and m["scalar_rejections"] == m["mismatches"], f"V6 rollback accounting {label}")
        check(1 + m["serial_steps"] + m["scalar_feed_calls"] + 3*m["terminal_batches"]
              == m["generated"], f"V6 decode steps {label}")
        check(m["tail_calls"] == m["tail_retries"] + m["terminal_batches"]
              and m["witness_checked"] == m["tail_calls"]
              and m["witness_matched"] == m["terminal_batches"]
              and m["witness_rejected"] == m["tail_retries"], f"V6 witness accounting {label}")
        return
    check(m["recovery_steps"] == m["replay_tokens"] + m["recovery_outputs"],
          f"V5 recovery steps {label}")
    check(m["buffer_allocs"] + m["buffer_hits"] + m["scalar_batches"]
          == m["batches"] + m["batch_errors"]
          and m["restores"] + m["terminal_rejects"] + m["scalar_rejections"] == m["mismatches"]
          and m["recovery_outputs"] == m["restores"], f"V5 rollback accounting {label}")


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
                      and m["fixed"] == (2 if mode in ("fixed2", "plain2") else 0), f"mode {label}")
                check(m["accepted"] + m["rejected"] == m["proposed"]
                      and m["rejected"] == m["discarded"] + m["mismatches"]
                      and 1 + m["accepted"] + m["bonuses"] + m["mismatches"]
                      + m["serial_steps"] + m.get("recovery_outputs", 0) == row["tokens"], f"accounting {label} {key}")
                check(m["retained"] <= row["peak"] and m["live_bytes"] <= m["table_bytes"]
                      and m["table_bytes"] <= m["retained"], f"storage {label} {key}")
                for field in ("proposed", "accepted"):
                    check(sum(m[f"{field}_{j}"] for j in range(1, 5)) == m[field],
                          f"order counts {label} {key}")
                    if mode in ("fixed2", "plain2"):
                        check(m[f"{field}_2"] == m[field], f"fixed order {label} {key}")
                where = f"{label} id={key}"
                check(m.get("opt") == "full" and m.get("ablate") == "none"
                      and m.get("disabled") == ("gain" if mode == "no-gain" else "none")
                      and m["admission"] and m["adaptive"] == (mode != "no-gain"),
                      f"incorrect control {where}")
                check_safety(m, mode, where, seq[-1].get("backend_state") if seq else None)
                check_rollback(m, where)
                check(m["probe_peak"] <= row["peak"], f"probe storage {where}")
                if m.get("prefix_restore_errors"):
                    check(not row["reused"], f"failed prefix counted as reuse {where}")
                for field in ("accepted", "proposed", "batches", "mismatches", "verify_ns",
                              "guard_save_ns", "recovery_ns"):
                    check(sum(met[field] for met in m["by_source"].values()) == m[field],
                          f"source total {field} {where}")
                for met in m["by_source"].values():
                    check(met["opportunities"] == met["batches"]+met["budget"]+met["skips"],
                          f"source opportunities {where}")
                check(m["gain_trials"] == m["batches"] + m["budget_skips"] + m["gain_skips"]
                      and m["protection_skips"] <= m["budget_skips"]
                      and m["shadow_hits"] <= m["shadow_checked"]
                      and m["verify1_calls"] + m["verify2_calls"] == m["batches"]
                      and m["recover0_calls"] + m["recover1_calls"] == m["restores"]
                      and m["verify1_ns"] + m["verify2_ns"] == m["verify_ns"]
                      and m["reuse_ns"] + m["allocate_ns"] == m["guard_save_ns"],
                      f"decision accounting {where}")
                if mode == "no-gain":
                    check(not (m["gain_bytes"] or m["gain_skips"] or m["shortened"]),
                          f"gain active {where}")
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
        if "safety" in seq[0]:
            for field in SAFETY_COUNTS:
                row[field] = total(field)
            row.update(safety=seq[0]["safety"], backend_state=seq[-1]["backend_state"],
                       probe_ms=total("probe_ns")/1e6, probe_peak=max(col("probe_peak")),
                       probe_reason=" | ".join(dict.fromkeys(filter(None, col("probe_reason")))),
                       safety_bytes=max(col("safety_bytes")),
                       batch_verifications=total("batches")-total("scalar_batches"),
                       serial_turns=col("backend_state").count("serial"))
            if "terminal_batches" in seq[0]:
                row.update(branch_mode=seq[0]["branch_mode"], plain=seq[0]["plain"],
                           pending_turns=col("backend_state").count("pending"),
                           scalar_feed_ms=total("scalar_feed_ns")/1e6,
                           terminal_verify_ms=total("tail_ns")/1e6)
                for field in V6_COUNTS:
                    row[field] = total(field)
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


def paired_rows(root, reference, size, standard, k=2):
    """Use the original reference and S for both additional pairs."""
    reverse, third = root / "reverse", root / "pair-3"
    if not reverse.exists() and not third.exists():
        return []
    for folder in (reverse, third):
        for mode in ("on", "off"):
            for tail in (".json", "-phases.json"):
                path = folder / f"{mode}-{k}S{tail}"
                check(path.is_file(), f"incomplete {folder.name} pair: missing {path}")
    pairs = []
    for i, folder in enumerate((root, reverse, third), 1):
        order = ("on", "off") if i == 2 else ("off", "on")
        row = dict(budget=f"{k}S", pair=i, order="-".join(order))
        for mode in order:
            seq = standard[mode] if i == 1 else read_run(folder, reference, mode, k, size=size)
            stats = aggregate(seq, "all")
            row[f"{mode}_s"] = stats["total_s"]
            row[f"{mode}_decode_ms"] = stats["decode_ms"]
            row[f"{mode}_peak_bytes"] = stats["peak_bytes"]
            if mode == "on":
                for field in ("safety", "backend_state", "probe_failures", "batch_errors",
                              "scalar_batches", "batch_verifications", "probe_ms",
                              "probe_calls", "probe_passes", "probe_skips", "terminal_batches",
                              "late_switch", "fork_switch", "tail_retries", "witness_missing",
                              "witness_checked", "witness_rejected", "witness_matched"):
                    row[field] = stats[field]
        row["off_over_on"] = row["off_s"] / row["on_s"]
        pairs.append(row)
    median = statistics.median(row["off_over_on"] for row in pairs)
    for row in pairs:
        row["median_off_over_on"] = median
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
    omitted = skip_v5(root)
    if omitted:
        print(f"WARNING: V5 comparison skipped (skip-v5.txt): {omitted}")
    turns, stats, orders, sources = [], [], [], []
    paired = {}
    for k in (2, 4):
        controls, standard = {}, {}
        for mode in MODES:
            if mode == "v5" and omitted:
                continue
            seq = read_run(root, ref, mode, k, size=size)
            if mode in ("on", "off"):
                standard[mode] = seq
            turns.extend(seq)
            if "ablate" in seq[0]:
                for item in load(root / f"{mode}-{k}S-phases.json"):
                    for source, metrics in item["metrics"]["by_source"].items():
                        sources.append(dict(capacity=f"{k}S",mode=mode,id=item["id"],
                                            source=source, **metrics))
            for group, rows in groups(seq):
                row = aggregate(rows, group)
                row["v5_omission"] = omitted
                if mode == "off":
                    controls[group] = row
                base = controls[group]
                row["speedup_vs_off"] = base["total_s"] / row["total_s"]
                if "decode_ms" in row:
                    row["decode_speedup"] = ratio(base["decode_ms"], row["decode_ms"])
                stats.append(row)
                if group == "all":
                    print(k, mode, "verified", "total_s", round(row["total_s"], 3),
                          "accepted/proposed", row.get("accepted"), row.get("proposed"),
                          "probes", row.get("probe_calls"), "terminal", row.get("terminal_batches"))
                if "proposed" in row:
                    for j in range(1, 5):
                        n = sum(r[f"proposed_{j}"] for r in rows)
                        a = sum(r[f"accepted_{j}"] for r in rows)
                        orders.append(dict(budget=f"{k}S", mode=mode, group=group, order=j,
                                           proposed=n, accepted=a, acceptance=ratio(a, n)))
        paired[k] = paired_rows(root, ref, size, standard, k)
    export(root / "sources.csv", sources)
    export(root / "turns.csv", turns)
    export(root / "groups.csv", stats)
    export(root / "cold-start.csv", [r for r in stats if r["group"] in
           ("first_request", "later_requests", "first_ticket", "later_tickets", "F10")])
    export(root / "orders.csv", orders)
    if (root / "extra").is_dir():
        if __package__:
            from .supplement import audit
        else:
            from supplement import audit
        audit(root / "extra", size)
    for k, pairs in paired.items():
        if pairs:
            export(root / f"paired-{k}S.csv", pairs)
            for row in pairs:
                print(f'{k}S pair {row["pair"]} ({row["order"]}) off/on = {row["off_over_on"]:.5f}x')
            print(f'{k}S median off/on = {pairs[0]["median_off_over_on"]:.5f}x')
        else:
            print(f"No supplementary pairs for {k}S. Skipped paired-{k}S.csv.")


if __name__ == "__main__":
    main()
