"""F10 跨轮变阶语言模型辅助解码（第一版：验证研究假设）。

只使用前面各轮已经确认的输出更新多阶 token 转移计数。解码时从最高阶开始
查找上下文，支持次数或置信度不足就退到更短阶；计数表按固定容量记账，超限
时淘汰最久未用的统计。候选串交给主模型用 predict_many 一次验证，部分接受
时恢复快照并只重放已接受的部分。

环境变量用于对照实验：
  F10_MODE=adaptive|fixed|off   默认 adaptive；off 关闭改动走逐 token 生成；
                                fixed 只用固定阶（F10_FIXED_ORDER，默认 2）
  F10_MAX_ORDER                 变阶最大阶数，默认 4
  F10_DRAFT_LEN                 单次候选最大长度，默认 6
  F10_MIN_SUPPORT               某一阶被采用所需的支持次数，默认 4
  F10_MIN_CONF                  最高票候选所需的最低占比，默认 0.9
  F10_MAX_INPUT                 允许投机的输入 token 上限，默认 512；更长的
                                输入保存/恢复状态代价高，只做逐 token 生成
"""
import os
import time
from collections import OrderedDict

from policy import Baseline
from runtime import Session

BOS = -1
NODE_BASE = 24          # 节点固定开销（键元组与计数字典头）
COUNTER_BYTES = 8       # 每个 (上下文, 后继) 计数
TOKEN_BYTES = 8         # 键中每个 token


def _env_int(name, default, low, high):
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _env_float(name, default, low, high):
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


class VariableOrderTable:
    """多阶 token 转移计数，按实际占用字节在固定容量的 arena 内做 LRU 淘汰。"""

    def __init__(self, capacity, max_order, fixed_order=None, min_support=2, min_conf=0.5):
        self.capacity = capacity
        self.max_order = max_order
        self.fixed_order = fixed_order
        self.min_support = min_support
        self.min_conf = min_conf
        self.nodes = OrderedDict()   # (order, context_tuple) -> [counts, total, bytes]
        self.used = 0
        self.evictions = 0
        self.counters = 0

    def _make_room(self, need, protect=None):
        if need > self.capacity:
            return False
        while self.used + need > self.capacity:
            if not self.nodes:
                return False
            key = next(iter(self.nodes))
            if key == protect and len(self.nodes) == 1:
                return False
            _, node = self.nodes.popitem(last=False)
            self.used -= node[2]
            self.counters -= len(node[0])
            self.evictions += 1
        return True

    def add_sequence(self, sequence):
        """用一轮已确认的输出序列更新 1..max_order 阶计数。"""
        if not sequence:
            return
        order_span = self.max_order
        padded = [BOS] * order_span + list(sequence)
        for index, token in enumerate(sequence):
            end = order_span + index            # 该 token 之前的上下文终点
            for order in range(1, order_span + 1):
                context = tuple(padded[end - order:end])
                self._add((order, context), token)

    def _add(self, key, token):
        node = self.nodes.get(key)
        order = key[0]
        if node is None:
            cost = NODE_BASE + TOKEN_BYTES * order + COUNTER_BYTES
            if not self._make_room(cost):
                return False
            self.nodes[key] = [{token: 1}, 1, cost]
            self.used += cost
            self.counters += 1
            return True
        self.nodes.move_to_end(key)
        counts, total, cost = node
        extra = 0 if token in counts else COUNTER_BYTES
        if extra and not self._make_room(extra, protect=key):
            return False
        counts[token] = counts.get(token, 0) + 1
        node[1] = total + 1
        if extra:
            node[2] = cost + extra
            self.used += extra
            self.counters += 1
        return True

    def _choose(self, order, context):
        node = self.nodes.get((order, context))
        if node is None:
            return None
        counts, total, _ = node
        if total < self.min_support:
            return None
        # 并列最高票视为证据不足，退到更短阶
        best_token = None
        best_count = 0
        tied = False
        for token, count in counts.items():
            if count > best_count:
                best_token, best_count, tied = token, count, False
            elif count == best_count:
                tied = True
        if tied or best_token is None or best_count / total < self.min_conf:
            return None
        return best_token, order, best_count, total

    def predict(self, history):
        """从当前已生成输出推断下一个 token，返回 (token, order, count, total)。"""
        span = self.max_order
        padded = [BOS] * span + list(history)
        length = len(padded)
        if self.fixed_order is not None:
            orders = (self.fixed_order,)
        else:
            orders = range(span, 0, -1)
        for order in orders:
            if order > length:
                continue
            context = tuple(padded[length - order:length])
            hit = self._choose(order, context)
            if hit is not None:
                self.nodes.move_to_end((order, context))
                return hit
        return None


class Policy(Baseline):
    # 默认快照准入与 LRU 淘汰保持不变；F10 只改解码阶段。
    pass


class Implementation(Session):
    def __init__(self, cpu, policy, probe=False, profile=None):
        super().__init__(cpu, policy, probe, profile)
        self.mode = os.environ.get("F10_MODE", "adaptive").strip().lower()
        if self.mode not in ("adaptive", "fixed", "off"):
            self.mode = "adaptive"
        self.max_order = _env_int("F10_MAX_ORDER", 4, 1, 8)
        self.fixed_order = _env_int("F10_FIXED_ORDER", 2, 1, 8)
        self.draft_len = _env_int("F10_DRAFT_LEN", 6, 1, 64)
        self.min_support = _env_int("F10_MIN_SUPPORT", 4, 1, 1000)
        self.min_conf = _env_float("F10_MIN_CONF", 0.9, 0.0, 1.0)
        self.max_input = _env_int("F10_MAX_INPUT", 512, 1, 4096)
        self.arena = 0
        self.table = None
        if self.mode != "off" and self.budget > 0:
            arena = min(256 * 1024, max(1024, self.budget // 64))
            arena = min(arena, self.budget // 4)
            if arena > 0:
                # 固定容量的统计表整块计入缓存限额，超限时表内按 LRU 淘汰。
                self.reserve(arena)
                self.arena = arena
                span = self.fixed_order if self.mode == "fixed" else self.max_order
                self.table = VariableOrderTable(
                    arena,
                    span,
                    fixed_order=self.fixed_order if self.mode == "fixed" else None,
                    min_support=self.min_support,
                    min_conf=self.min_conf,
                )

    def _draft(self, history, max_tokens):
        draft = []
        orders = {}
        for _ in range(max_tokens):
            hit = self.table.predict(history)
            if hit is None:
                break
            token, order = hit[0], hit[1]
            draft.append(token)
            orders[order] = orders.get(order, 0) + 1
            history.append(token)
            if self.cpu.eog(token):
                break
        return draft, orders

    def decode(self, req, token, pos, emit_token):
        if self.table is None:
            super().decode(req, token, pos, emit_token)
            return
        clock = time.perf_counter_ns
        metrics = self.metrics
        table_entries_start = len(self.table.nodes)
        table_bytes_start = self.table.used
        input_tokens = len(self.input_tokens)
        speculate = input_tokens <= self.max_input

        limit = req.limit
        output = []
        emitted = 0
        pending = token
        feed_pos = pos

        proposed = accepted = batch_accepted = 0
        verify_calls = verify_full = verify_reject = 0
        verify_tokens = verify_ns = snapshot_ns = restore_ns = replay_ns = 0
        snapshot_calls = replay_tokens = single_feeds = bonus_tokens = 0
        order_hist = {}

        while True:
            emit_token(pending)
            output.append(pending)
            emitted += 1
            if self.cpu.eog(pending) or emitted >= limit:
                break
            remaining = limit - emitted
            max_draft = min(self.draft_len, remaining)
            draft, used_orders = (self._draft(list(output), max_draft)
                                  if speculate and max_draft > 0 else ([], {}))
            if not draft:
                pending = self.cpu.feed([pending], feed_pos)
                feed_pos += 1
                single_feeds += 1
                continue
            for order, count in used_orders.items():
                order_hist[str(order)] = order_hist.get(str(order), 0) + count
            proposed += len(draft)
            ids = [pending] + draft
            n = len(ids)
            if feed_pos + n > 4096:
                raise ValueError("invalid candidate run")

            # 主模型批量核对候选（用于统计验证耗时与批量接受率）。
            tick = clock()
            snapshot = self.cpu.save(self.cpu.size())
            snapshot_ns += clock() - tick
            snapshot_calls += 1

            tick = clock()
            preds = self.cpu.predict_many(ids, feed_pos)
            verify_ns += clock() - tick
            verify_calls += 1
            verify_tokens += n
            d = len(draft)
            bacc = 0
            while bacc < d and draft[bacc] == preds[bacc]:
                bacc += 1
            batch_accepted += bacc

            # 本模型的循环状态在批量前向与逐 token 前向间存在差异；恢复快照后
            # 用逐 token 前向确认已接受部分，保证状态和输出与无缓存参考一致。
            tick = clock()
            self.cpu.restore(snapshot, feed_pos)
            restore_ns += clock() - tick

            pos = feed_pos
            fed = pending
            acc = 0
            next_pending = None
            stopped = False
            for i in range(d):
                tick = clock()
                nxt = self.cpu.feed([fed], pos)
                replay_ns += clock() - tick
                replay_tokens += 1
                pos += 1
                if nxt == draft[i]:
                    acc += 1
                    tok = draft[i]
                    emit_token(tok)
                    output.append(tok)
                    emitted += 1
                    if self.cpu.eog(tok) or emitted >= limit:
                        stopped = True
                        break
                    fed = tok
                else:
                    next_pending = nxt
                    break
            accepted += acc
            if stopped:
                break
            if next_pending is not None:
                verify_reject += 1
                pending = next_pending
                feed_pos = pos
            else:
                verify_full += 1
                bonus_tokens += 1
                tick = clock()
                pending = self.cpu.feed([fed], pos)
                replay_ns += clock() - tick
                replay_tokens += 1
                feed_pos = pos + 1

        self.table.add_sequence(tuple(output))
        metrics.update({
            "f10_generated": emitted,
            "f10_input_tokens": input_tokens,
            "f10_speculate": int(speculate),
            "f10_proposed": proposed,
            "f10_accepted": accepted,
            "f10_rejected": proposed - accepted,
            "f10_batch_accepted": batch_accepted,
            "f10_verify_calls": verify_calls,
            "f10_verify_full_calls": verify_full,
            "f10_verify_reject_calls": verify_reject,
            "f10_verify_tokens": verify_tokens,
            "f10_bonus_tokens": bonus_tokens,
            "f10_single_feeds": single_feeds,
            "f10_replay_tokens": replay_tokens,
            "f10_verify_ns": verify_ns,
            "f10_snapshot_ns": snapshot_ns,
            "f10_snapshot_calls": snapshot_calls,
            "f10_rollback_ns": restore_ns,
            "f10_replay_ns": replay_ns,
            "f10_table_entries_start": table_entries_start,
            "f10_table_bytes_start": table_bytes_start,
            "f10_table_entries": len(self.table.nodes),
            "f10_table_counters": self.table.counters,
            "f10_table_bytes": self.table.used,
            "f10_table_arena": self.arena,
            "f10_table_evictions": self.table.evictions,
        })
        for order, count in order_hist.items():
            metrics["f10_order_" + str(order)] = count
