"""F10 跨轮变阶语言模型辅助解码：本地边界测试（无需模型权重）。

第二版默认只在候选能覆盖本轮结尾时做尾部批量验证；测试覆盖尾部直出、
拒绝回退重放、漂移/错误预测恢复、收尾截断、跳过非尾部候选与固定阶退路。
运行：python3 solution/test_f10.py
"""
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "framework"))
sys.path.insert(0, str(ROOT))

from policy import Baseline
from runtime import Request, Session, run_turn
from solution.impl import BOS, Implementation, Policy, VariableOrderTable


@contextmanager
def env(**values):
    keys = ("F10_MODE", "F10_MAX_ORDER", "F10_FIXED_ORDER", "F10_DRAFT_LEN",
            "F10_MIN_SUPPORT", "F10_MIN_CONF", "F10_TAIL_MIN", "F10_MAX_BATCH",
            "F10_MAX_INPUT")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            if k in values and values[k] is not None:
                os.environ[k] = str(values[k])
            else:
                os.environ.pop(k, None)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class ScriptCPU:
    """确定性模拟主模型：状态匹配某请求的输入后，贪心输出固定脚本，脚本末尾为 EOG(0)。"""

    def __init__(self):
        self.scripts = []
        self.state = []

    def add(self, text, output, index):
        tokens = tuple((text + "|" + str(index)).encode("utf-8"))
        self.scripts.append((tokens, tuple(output)))
        return tokens

    def encode(self, text, bos):
        return tuple(text.encode("utf-8"))

    def _next(self):
        best = None
        for prompt, output in self.scripts:
            if len(self.state) >= len(prompt) and tuple(self.state[:len(prompt)]) == prompt:
                if best is None or len(prompt) > len(best[0]):
                    best = (prompt, output)
        if best is None:
            return 0
        prompt, output = best
        k = len(self.state) - len(prompt)
        return output[k] if k < len(output) else 0

    def feed(self, ids, pos):
        if not ids or pos != len(self.state) or pos + len(ids) > 4096:
            raise ValueError("invalid feed")
        self.state.extend(ids)
        return self._next()

    def predict_many(self, ids, pos):
        if not ids or len(ids) > 512 or pos < 0 or pos + len(ids) > 4096:
            raise ValueError("invalid candidate run")
        if pos != len(self.state):
            raise ValueError("invalid candidate position")
        out = []
        for tok in ids:
            self.state.append(tok)
            out.append(self._next())
        return tuple(out)

    def size(self):
        return len(self.state)

    def save(self, length):
        if length != self.size():
            raise ValueError("invalid snapshot length")
        return bytearray(self.state)

    def save_into(self, block):
        if len(block) != self.size():
            raise ValueError("invalid snapshot buffer")
        block[:] = bytearray(self.state)

    def restore(self, block, pos):
        if len(block) != pos:
            raise ValueError("invalid snapshot position")
        self.state = list(block)

    def clear(self):
        self.state = []

    def eog(self, token):
        return token == 0

    def threads(self, gen, pre):
        if not (1 <= gen <= 8 and 1 <= pre <= 8):
            raise ValueError("invalid threads")


class DriftingCPU(ScriptCPU):
    """批量前向返回不可信预测并扰动状态，用于验证恢复快照+逐 token 重放。"""

    def predict_many(self, ids, pos):
        out = super().predict_many(ids, pos)
        self.state.extend([99] * len(ids))
        return tuple(251 for _ in out)


class LastWrongCPU(ScriptCPU):
    """前 n-1 个预测正确、最后一个预测错误，模拟真实模型尾部 bonus 漂移。"""

    def predict_many(self, ids, pos):
        out = list(super().predict_many(ids, pos))
        if out:
            out[-1] = 999
        return tuple(out)


def make_cpu(scripts, cls=ScriptCPU):
    cpu = cls()
    for i, (text, output) in enumerate(scripts):
        cpu.add(text, output, i)
    return cpu


def make_requests(scripts, limits=None):
    requests = []
    for i, (text, _) in enumerate(scripts):
        limit = limits[i] if limits else 16
        requests.append(Request(i, 1, i + 1, limit, text, "|" + str(i)))
    return requests


def run_all(factory, cpu, requests):
    tokens = {}
    reused = {}
    metrics = {}
    peaks = {}

    def emit(kind, q, v):
        if kind == "T":
            tokens.setdefault(q, []).append(v)
        elif kind == "D":
            reused[q] = v
        elif kind == "END":
            peaks[q] = v

    session = factory(cpu)
    for req in requests:
        run_turn(session, req, emit)
        metrics[req.id] = dict(getattr(session, "metrics", {}))
    return session, tokens, reused, metrics, peaks


class F10Tests(unittest.TestCase):
    def baseline(self, scripts, limits=None):
        cpu = make_cpu(scripts)
        requests = make_requests(scripts, limits)
        session, tokens, _, _, _ = run_all(lambda c: Session(c, Baseline(4096, 8)), cpu, requests)
        return tokens, requests

    def impl_run(self, scripts, limits=None, budget=1 << 20, cpu_cls=ScriptCPU, **options):
        cpu = make_cpu(scripts, cpu_cls)
        requests = make_requests(scripts, limits)
        with env(**options):
            session, tokens, reused, metrics, peaks = run_all(
                lambda c: Implementation(c, Policy(budget, 8)), cpu, requests)
        return session, tokens, reused, metrics, peaks, requests

    def test_tail_eog_full_accept_emits_directly(self):
        scripts = [("eogtail1", [10, 11, 12, 13, 14, 15]),
                   ("eogtail2", [10, 11, 12, 13, 14, 15])]
        limits = [16, 10]
        ref, _ = self.baseline(scripts, limits)
        session, tokens, _, metrics, peaks, _ = self.impl_run(
            scripts, limits, F10_MODE="adaptive", F10_MAX_ORDER=4,
            F10_DRAFT_LEN=6, F10_MIN_SUPPORT=1, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        first, second = metrics[0], metrics[1]
        self.assertEqual(first["f10_proposed"], 0)
        self.assertEqual(first["f10_verify_calls"], 0)
        self.assertGreater(first["f10_table_entries"], 0)
        self.assertGreater(second["f10_proposed"], 0)
        self.assertEqual(second["f10_accepted"], second["f10_proposed"])
        self.assertEqual(second["f10_verify_calls"], 1)
        self.assertEqual(second["f10_verify_full_calls"], 1)
        self.assertEqual(second["f10_verify_reject_calls"], 0)
        self.assertEqual(second["f10_snapshot_calls"], 1)
        self.assertEqual(second["f10_replay_tokens"], 0)
        self.assertEqual(second["f10_single_feeds"], 0)
        self.assertEqual(second["f10_bonus_tokens"], 0)  # EOG 本身作为候选被确认
        self.assertEqual(second["f10_direct_tokens"], second["f10_proposed"])
        self.assertEqual(tokens[1][-1], 0)
        self.assertGreater(second["f10_table_bytes"], 0)
        self.assertLessEqual(second["f10_table_bytes"], second["f10_table_arena"])
        self.assertLessEqual(second["f10_table_arena"], (1 << 20) // 4)
        for peak in peaks.values():
            self.assertLessEqual(peak, 1 << 20)

    def test_tail_limit_full_cover_emits_directly(self):
        scripts = [("limit1", [10, 11, 12, 13, 14, 15, 16, 17]),
                   ("limit2", [10, 11, 12, 13, 14, 15, 16, 17])]
        limits = [16, 6]
        ref, _ = self.baseline(scripts, limits)
        _, tokens, _, metrics, _, _ = self.impl_run(
            scripts, limits, F10_MODE="adaptive", F10_DRAFT_LEN=6,
            F10_MIN_SUPPORT=1, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        second = metrics[1]
        self.assertEqual(len(tokens[1]), 6)
        self.assertEqual(second["f10_verify_calls"], 1)
        self.assertEqual(second["f10_verify_full_calls"], 1)
        self.assertEqual(second["f10_bonus_tokens"], 0)
        self.assertEqual(second["f10_direct_tokens"], 5)
        self.assertEqual(second["f10_replay_tokens"], 0)
        self.assertEqual(second["f10_single_feeds"], 0)
        # 候选完整覆盖剩余 5 个 token，逐个与批量预测核对后全部直达
        self.assertEqual(second["f10_proposed"], 5)
        self.assertEqual(second["f10_accepted"], 5)
        self.assertEqual(second["f10_rejected"], 0)

    def test_unverified_last_prediction_is_not_emitted(self):
        # 批量前向最后一个预测漂移时，必须回退到逐 token 前向，不能直接发出未核对 token。
        scripts = [("last1", [10, 11, 12, 13, 14, 15]),
                   ("last2", [10, 11, 12, 13, 14, 15])]
        limits = [16, 6]
        ref, _ = self.baseline(scripts, limits)
        _, tokens, _, metrics, _, _ = self.impl_run(
            scripts, limits, cpu_cls=LastWrongCPU, F10_MODE="adaptive",
            F10_DRAFT_LEN=6, F10_MIN_SUPPORT=1, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        second = metrics[1]
        self.assertEqual(second["f10_proposed"], 5)
        self.assertEqual(second["f10_batch_accepted"], 4)
        self.assertEqual(second["f10_verify_reject_calls"], 1)
        self.assertEqual(second["f10_direct_tokens"], 0)
        self.assertEqual(second["f10_accepted"], 5)
        self.assertEqual(second["f10_replay_tokens"], 5)
        self.assertEqual(second["f10_single_feeds"], 0)

    def test_tail_rejection_restores_and_replays_sequentially(self):
        scripts = [("rejtail1", [10, 11, 12, 13, 14, 15]),
                   ("rejtail2", [10, 11, 12, 13, 14, 15]),
                   ("rejtail3", [10, 11, 12, 13, 14, 19])]
        limits = [16, 16, 7]
        ref, _ = self.baseline(scripts, limits)
        _, tokens, _, metrics, _, _ = self.impl_run(
            scripts, limits, F10_MODE="adaptive", F10_DRAFT_LEN=6,
            F10_MIN_SUPPORT=1, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        third = metrics[2]
        self.assertEqual(tokens[2], [10, 11, 12, 13, 14, 19, 0])
        self.assertEqual(third["f10_verify_calls"], 1)
        self.assertEqual(third["f10_verify_reject_calls"], 1)
        self.assertEqual(third["f10_direct_tokens"], 0)
        self.assertEqual(third["f10_batch_accepted"], 4)
        self.assertEqual(third["f10_accepted"], 4)
        self.assertEqual(third["f10_rejected"], third["f10_proposed"] - 4)
        # 恢复快照后逐 token 重放 pending + 4 个已接受候选，再回到逐 token 生成
        self.assertEqual(third["f10_replay_tokens"], 5)
        self.assertGreaterEqual(third["f10_single_feeds"], 1)

    def test_non_tail_draft_is_skipped_without_verify_or_snapshot(self):
        scripts = [("skip1", [10, 11, 12, 13, 14, 15]),
                   ("skip2", [10, 11, 12, 13, 14, 15])]
        limits = [16, 16]
        ref, _ = self.baseline(scripts, limits)
        # 候选长度限制为 1，剩余额度大于 2 时无法收尾，应全部跳过
        _, tokens, _, metrics, _, _ = self.impl_run(
            scripts, limits, F10_MODE="adaptive", F10_DRAFT_LEN=1,
            F10_TAIL_MIN=3, F10_MIN_SUPPORT=1, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        second = metrics[1]
        self.assertGreater(second["f10_skipped_calls"], 0)
        self.assertGreater(second["f10_skipped_tokens"], 0)
        self.assertEqual(second["f10_proposed"], 0)
        self.assertEqual(second["f10_verify_calls"], 0)
        self.assertEqual(second["f10_snapshot_calls"], 0)
        self.assertEqual(second["f10_direct_tokens"], 0)
        self.assertEqual(second["f10_replay_tokens"], 0)
        self.assertEqual(second["f10_single_feeds"], second["f10_generated"] - 1)

    def test_batch_drift_with_wrong_predictions_still_matches_reference(self):
        # 批量前向返回错误预测并扰动状态，也应恢复快照后逐 token 确认并产出参考输出。
        scripts = [("drift1", [10, 11, 12, 13, 14, 15]),
                   ("drift2", [10, 11, 12, 13, 14, 15])]
        limits = [16, 10]
        ref, _ = self.baseline(scripts, limits)
        _, tokens, _, metrics, _, _ = self.impl_run(
            scripts, limits, cpu_cls=DriftingCPU, F10_MODE="adaptive",
            F10_MAX_ORDER=4, F10_DRAFT_LEN=6, F10_MIN_SUPPORT=1, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        second = metrics[1]
        self.assertEqual(second["f10_proposed"], 6)
        self.assertEqual(second["f10_batch_accepted"], 0)
        self.assertEqual(second["f10_verify_reject_calls"], 1)
        self.assertEqual(second["f10_direct_tokens"], 0)
        self.assertEqual(second["f10_accepted"], second["f10_proposed"])
        self.assertEqual(second["f10_replay_tokens"], 6)
        self.assertEqual(second["f10_single_feeds"], 0)
        self.assertEqual(second["f10_single_feeds"] + second["f10_replay_tokens"],
                         second["f10_generated"] - 1)

    def test_eog_draft_and_limit_truncation(self):
        scripts = [
            ("eog1", [20, 21, 20, 21, 20]),
            ("eog2", [20, 21, 20, 21, 20]),
            ("eog3", [20, 21, 20, 21, 20]),
        ]
        limits = [12, 12, 4]
        ref, _ = self.baseline(scripts, limits)
        _, tokens, _, metrics, _, _ = self.impl_run(
            scripts, limits, F10_MODE="adaptive", F10_MAX_ORDER=4,
            F10_DRAFT_LEN=4, F10_MIN_SUPPORT=2, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        self.assertEqual(len(tokens[2]), 4)
        self.assertEqual(tokens[2], [20, 21, 20, 21])
        third = metrics[2]
        self.assertEqual(third["f10_verify_calls"], 1)
        self.assertEqual(third["f10_verify_full_calls"], 1)
        self.assertEqual(third["f10_proposed"], 3)
        self.assertEqual(third["f10_accepted"], 3)
        self.assertEqual(third["f10_bonus_tokens"], 0)
        self.assertEqual(third["f10_direct_tokens"], 3)
        self.assertEqual(min(limits), 4)
        self.assertEqual(tokens[1][-1], 0)  # EOG 被接受后立即停止

    def test_variable_order_backoff_and_fixed_order(self):
        # 三阶/二阶上下文都出现并列，一阶统计更集中，应变阶退化到一阶。
        sequences = ([5, 1, 2, 3, 4], [6, 1, 2, 3, 7], [9, 8, 3, 4], [9, 8, 3, 4])
        table = VariableOrderTable(8192, max_order=4, min_support=2, min_conf=0.5)
        for seq in sequences:
            table.add_sequence(seq)
        hit = table.predict([1, 2, 3])
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], 4)
        self.assertEqual(hit[1], 1)

        fixed = VariableOrderTable(8192, max_order=2, fixed_order=2,
                                   min_support=2, min_conf=0.5)
        for seq in sequences:
            fixed.add_sequence(seq)
        self.assertIsNone(fixed.predict([1, 2, 3]))  # 固定二阶不退化

        # 支持次数不足的长阶也退化：只出现一次的高阶上下文不算充分证据。
        sparse = VariableOrderTable(8192, max_order=4, min_support=2, min_conf=0.5)
        sparse.add_sequence([1, 2, 3, 4])
        self.assertIsNone(sparse.predict([1, 2, 3]))
        sparse.add_sequence([8, 9, 3, 4])
        sparse.add_sequence([8, 9, 3, 4])
        hit = sparse.predict([1, 2, 3])
        self.assertEqual(hit[0], 4)
        self.assertLess(hit[1], 4)

        # 并列最高票同样视为证据不足
        tie = VariableOrderTable(8192, max_order=1, min_support=1, min_conf=0.5)
        tie.add_sequence([7, 1])
        tie.add_sequence([7, 2])
        self.assertIsNone(tie.predict([7]))

        # fixed 模式走固定阶表且输出仍与参考一致
        scripts = [("fixed1", [10, 11, 12, 13]), ("fixed2", [10, 11, 12, 13])]
        ref, _ = self.baseline(scripts, [8, 8])
        _, tokens, _, metrics, _, _ = self.impl_run(
            scripts, [8, 8], F10_MODE="fixed", F10_FIXED_ORDER=2,
            F10_MIN_SUPPORT=1, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        self.assertIn("f10_proposed", metrics[1])

    def test_table_capacity_and_lru_eviction(self):
        table = VariableOrderTable(200, max_order=2, min_support=1, min_conf=0.0)
        for i in range(60):
            table.add_sequence([100 + i, 200 + i, 100 + i])
        self.assertLessEqual(table.used, 200)
        self.assertGreater(table.evictions, 0)
        self.assertLessEqual(table.counters, sum(len(n[0]) for n in table.nodes.values()))
        # 最近更新的上下文仍可用
        table.add_sequence([1, 2, 1, 2])
        self.assertIsNotNone(table.predict([1]))

    def test_cold_start_metrics_and_disabled_mode(self):
        scripts = [("cold1", [10, 11, 10, 11, 10]), ("cold2", [10, 11, 10, 11, 10])]
        ref, _ = self.baseline(scripts)

        _, tokens, _, metrics, _, _ = self.impl_run(scripts, F10_MODE="off")
        self.assertEqual(tokens, ref)
        self.assertNotIn("f10_proposed", metrics[0])
        self.assertNotIn("f10_proposed", metrics[1])

        session, tokens, _, metrics, peaks, _ = self.impl_run(
            scripts, budget=1000, F10_MODE="adaptive", F10_MAX_ORDER=4,
            F10_DRAFT_LEN=4, F10_MIN_SUPPORT=2, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        self.assertLessEqual(session.peak, 1000)
        self.assertLessEqual(session.used, session.peak)
        self.assertEqual(metrics[0]["f10_table_entries_start"], 0)
        self.assertEqual(metrics[0]["f10_proposed"], 0)
        self.assertEqual(metrics[0]["f10_verify_calls"], 0)
        self.assertEqual(metrics[0]["f10_snapshot_calls"], 0)
        self.assertGreater(metrics[0]["f10_table_bytes"], 0)
        for peak in peaks.values():
            self.assertLessEqual(peak, 1000)

    def test_long_input_gate_disables_speculation(self):
        scripts = [("gate1", [10, 11, 10, 11, 10]), ("gate2", [10, 11, 10, 11, 10])]
        ref, _ = self.baseline(scripts)
        _, tokens, _, metrics, _, _ = self.impl_run(
            scripts, F10_MODE="adaptive", F10_MAX_INPUT=4,
            F10_MAX_ORDER=4, F10_DRAFT_LEN=4, F10_MIN_SUPPORT=2, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        self.assertEqual(metrics[1]["f10_speculate"], 0)
        self.assertEqual(metrics[1]["f10_proposed"], 0)
        self.assertEqual(metrics[1]["f10_verify_calls"], 0)
        self.assertEqual(metrics[1]["f10_snapshot_calls"], 0)
        self.assertGreater(metrics[1]["f10_table_bytes"], 0)

    def test_small_budget_never_speculates(self):
        # 预算只够统计表 arena，没有快照空间时仍须逐 token 正确输出。
        scripts = [("tiny1", [10, 11, 10, 11]), ("tiny2", [10, 11, 10, 11])]
        ref, _ = self.baseline(scripts)
        session, tokens, _, metrics, peaks, _ = self.impl_run(
            scripts, budget=64, F10_MODE="adaptive", F10_MAX_ORDER=4,
            F10_DRAFT_LEN=4, F10_MIN_SUPPORT=1, F10_MIN_CONF=0.5)
        self.assertEqual(tokens, ref)
        self.assertLessEqual(session.peak, 64)
        for peak in peaks.values():
            self.assertLessEqual(peak, 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
