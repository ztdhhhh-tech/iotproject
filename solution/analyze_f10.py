"""查看 F10 指标：接受率（冷启动/后续）、尾部直出、表大小和每 token 耗时。

用法：
  python3 solution/analyze_f10.py results/dev-v1
  python3 solution/analyze_f10.py results/dev-v2
目录中应有 off-2S.json、on-2S.json、on-2S-phases.json（以及 4S 对应文件）。
第一版没有尾部直出/跳过字段时按 0 显示，便于两版对照。
"""
import json
import sys
from pathlib import Path

TARGET_IDS = set(range(0, 6)) | set(range(12, 18)) | set(range(24, 30)) | set(range(36, 42))


def load(path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def rate(accepted, proposed):
    return f"{accepted / proposed:.3f}" if proposed else "—"


def report(folder, level):
    off = load(folder / f"off-{level}.json")
    on = load(folder / f"on-{level}.json")
    phases = load(folder / f"on-{level}-phases.json")
    if not off or not on or not phases:
        return
    by_id = {row["id"]: row for row in phases}
    off_total = off["summary"]["total_ms"]
    on_total = on["summary"]["total_ms"]
    print(f"\n=== {folder} / {level} ===")
    print(f"总耗时 off={off_total:.1f} ms  on={on_total:.1f} ms  "
          f"加速比={off_total / on_total:.3f}")
    print(f"首 token P95 off={off['summary']['p95_ms']:.2f} ms  on={on['summary']['p95_ms']:.2f} ms")
    print(f"TPOT off={off['summary']['tpot_ms']:.3f} ms  on={on['summary']['tpot_ms']:.3f} ms")
    print(f"缓存峰值 off={off['summary']['peak']} B  on={on['summary']['peak']} B")

    groups = {
        "目标请求(0-5,12-17,24-29,36-41)": TARGET_IDS,
        "冷启动-任务1": set(range(0, 6)),
        "后续目标-任务3/5/7": set(range(12, 18)) | set(range(24, 30)) | set(range(36, 42)),
        "全部48轮": set(range(48)),
    }
    print("\n汇总            轮数  提出   接受  接受率  批接受  验证调用 拒绝调用 直出tok 重放tok 跳过调用  表最大B  解码ms/tok  总耗时ms(off/on)")
    for name, ids in groups.items():
        rows = [by_id[i] for i in sorted(ids) if i in by_id]
        prop = sum(r["metrics"].get("f10_proposed", 0) for r in rows)
        acc = sum(r["metrics"].get("f10_accepted", 0) for r in rows)
        bacc = sum(r["metrics"].get("f10_batch_accepted", 0) for r in rows)
        calls = sum(r["metrics"].get("f10_verify_calls", 0) for r in rows)
        reject = sum(r["metrics"].get("f10_verify_reject_calls", 0) for r in rows)
        direct = sum(r["metrics"].get("f10_direct_tokens", 0) for r in rows)
        replay = sum(r["metrics"].get("f10_replay_tokens", 0) for r in rows)
        skipped = sum(r["metrics"].get("f10_skipped_calls", 0) for r in rows)
        max_bytes = max((r["metrics"].get("f10_table_bytes", 0) for r in rows), default=0)
        gen = sum(r["metrics"].get("f10_generated", 0) for r in rows)
        decode_ms = sum(r["decode_ns"] for r in rows) / 1e6
        per_tok = decode_ms / gen if gen else 0.0
        off_ms = sum(off["records"][str(r["id"])]["elapsed_ms"] for r in rows)
        on_ms = sum(on["records"][str(r["id"])]["elapsed_ms"] for r in rows)
        print(f"{name:<24} {len(rows):>3} {prop:>5} {acc:>6} {rate(acc, prop):>6} {bacc:>6} "
              f"{calls:>8} {reject:>8} {direct:>7} {replay:>7} {skipped:>8} {max_bytes:>9} "
              f"{per_tok:>10.2f} {off_ms:>8.1f}/{on_ms:.1f}")
        verify_ms = sum(r["metrics"].get("f10_verify_ns", 0) for r in rows) / 1e6
        snapshot_ms = sum(r["metrics"].get("f10_snapshot_ns", 0) for r in rows) / 1e6
        rollback_ms = sum(r["metrics"].get("f10_rollback_ns", 0) for r in rows) / 1e6
        replay_ms = sum(r["metrics"].get("f10_replay_ns", 0) for r in rows) / 1e6
        print(f"  分段: 批量验证 {verify_ms:.1f} ms  快照 {snapshot_ms:.1f} ms  回退 {rollback_ms:.1f} ms  "
              f"逐token重放 {replay_ms:.1f} ms  单token直出 "
              f"{sum(r['metrics'].get('f10_single_feeds', 0) for r in rows)} 次  跳过候选 "
              f"{sum(r['metrics'].get('f10_skipped_tokens', 0) for r in rows)} 个")

    print("\n逐任务（目标请求所在任务）：")
    print("任务 场景      off_ms    on_ms   比值  提出  接受  接受率  直出tok  表最大B  峰值B")
    for task in sorted({by_id[i]["task"] for i in TARGET_IDS}):
        ids = [i for i in sorted(TARGET_IDS) if by_id[i]["task"] == task]
        rows = [by_id[i] for i in ids]
        off_ms = sum(off["records"][str(i)]["elapsed_ms"] for i in ids)
        on_ms = sum(on["records"][str(i)]["elapsed_ms"] for i in ids)
        prop = sum(r["metrics"].get("f10_proposed", 0) for r in rows)
        acc = sum(r["metrics"].get("f10_accepted", 0) for r in rows)
        direct = sum(r["metrics"].get("f10_direct_tokens", 0) for r in rows)
        max_bytes = max((r["metrics"].get("f10_table_bytes", 0) for r in rows), default=0)
        peak = max(on["records"][str(i)]["peak"] for i in ids)
        scenario = off["tasks"][str(task)]["scenario"]
        print(f"{task:>3} {scenario:<6} "
              f"{off_ms:>9.1f} {on_ms:>8.1f} {off_ms / on_ms if on_ms else 0:>6.3f} "
              f"{prop:>5} {acc:>6} {rate(acc, prop):>6} {direct:>7} {max_bytes:>9} {peak:>8}")

    print("\n逐轮目标请求（id, task, turn, 提出, 接受, 批接受, 验证, 拒绝, 直出, 重放, 跳过调用, 表B, token, 解码ms/token, on_ms):")
    for qid in sorted(TARGET_IDS):
        if qid not in by_id:
            continue
        row = by_id[qid]
        m = row["metrics"]
        gen = m.get("f10_generated", len(on["records"][str(qid)]["tokens"]))
        decode_tok = row["decode_ns"] / 1e6 / gen if gen else 0.0
        print(f"{qid:>3} {row['task']:>2} {row['turn']:>2} "
              f"{m.get('f10_proposed', 0):>4} {m.get('f10_accepted', 0):>4} "
              f"{m.get('f10_batch_accepted', 0):>4} "
              f"{m.get('f10_verify_calls', 0):>4} {m.get('f10_verify_reject_calls', 0):>4} "
              f"{m.get('f10_direct_tokens', 0):>4} {m.get('f10_replay_tokens', 0):>4} "
              f"{m.get('f10_skipped_calls', 0):>4} {m.get('f10_table_bytes', 0):>7} "
              f"{gen:>5} {decode_tok:>11.2f} {on['records'][str(qid)]['elapsed_ms']:>8.1f}")


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/dev-v1")
    if not folder.is_dir():
        raise SystemExit(f"目录不存在：{folder}")
    levels = [level for level in ("2S", "4S") if (folder / f"on-{level}.json").is_file()]
    if not levels:
        raise SystemExit(f"{folder} 中未找到 on-2S.json / on-4S.json")
    for level in levels:
        report(folder, level)


if __name__ == "__main__":
    main()
