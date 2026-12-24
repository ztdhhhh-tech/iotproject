"""F10 跨轮变阶语言模型辅助解码（第二版：按实测结果改为尾部批量验证）。

第一版实测：跨轮 1–4 阶转移计数在目标请求上接受率 1.000，但本课程版 Qwen4
的批量前向存在两个限制：(1) 批量后的模型状态与逐 token 前向不同，不能直接
接着做逐 token 生成；(2) 批量对最后一个位置的预测也可能与逐 token 不同
（公开集请求 38 的最后一个 token 即出现偏差）。因此第一版恢复快照并逐 token
重放已接受候选，重放次数与基线相同，批量验证、快照保存/恢复全部变成额外
开销，整体没有加速。第二版据此改为：

- 只在候选串完整覆盖本轮剩余输出（达到 limit 或命中 EOG）时调用
  predict_many；输入 pending + 候选前 n-1 个 token，逐位核对全部 n 个
  预测，全部一致时直接发出这 n 个已核对的 token，不再恢复快照或逐 token
  重放——本轮结束后状态会被清空。未核对的预测（例如模型额外给出的 bonus）
  一律不直接发出。
- 批量长度受 F10_MAX_BATCH 限制（默认 8）；更长或不能完整收尾的候选只做
  转移表查找、不发起验证/快照（记入 skipped 指标），避免第一版在非尾部位置
  付出的无效开销。
- 批量被拒时恢复到验证前快照，用逐 token feed 依次确认已接受部分并取得
  下一 token；输出与无缓存参考逐 token 一致。

只使用前面各轮已经确认的输出更新多阶 token 转移计数；不读取、不索引本轮
输入或历史输入，也不解析 JSON。

环境变量用于对照实验：
  F10_MODE=adaptive|fixed|off   默认 adaptive；off 关闭改动走逐 token 生成；
                                fixed 只用固定阶（F10_FIXED_ORDER，默认 2）
  F10_MAX_ORDER                 变阶最大阶数，默认 4
  F10_DRAFT_LEN                 单次候选最大长度，默认 6
  F10_MIN_SUPPORT               某一阶被采用所需的支持次数，默认 4
  F10_MIN_CONF                  最高票候选所需的最低占比，默认 0.9
  F10_TAIL_MIN                  尾部批量至少要处理的 token 数，默认 3；
                                更短的尾部批量可能抵不过快照与验证开销
  F10_MAX_BATCH                 单次 predict_many 的最大批量，默认 8
  F10_MAX_INPUT                 允许投机的输入 token 上限，默认 2048；第二版
                                每个有效尾部只快照一次，长日志也可尾部投机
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
        self.tail_min = _env_int("F10_TAIL_MIN", 3, 2, 64)
        self.max_batch = _env_int("F10_MAX_BATCH", 8, 2, 512)
        self.max_input = _env_int("F10_MAX_INPUT", 2048, 1, 4096)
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
        """从当前输出前缀查表生成候选，返回 [(token, order), ...]。"""
        draft = []
        for _ in range(max_tokens):
            hit = self.table.predict(history)
            if hit is None:
                break
            draft.append((hit[0], hit[1]))
            history.append(hit[0])
            if self.cpu.eog(hit[0]):
                break
        return draft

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
        direct_tokens = skipped_calls = skipped_tokens = 0
        order_hist = {}

        while True:
            emit_token(pending)
            output.append(pending)
            emitted += 1
            if self.cpu.eog(pending) or emitted >= limit:
                break
            remaining = limit - emitted
            draft = (self._draft(list(output), min(self.draft_len, remaining))
                     if speculate and remaining > 0 else [])
            if not draft:
                pending = self.cpu.feed([pending], feed_pos)
                feed_pos += 1
                single_feeds += 1
                continue

            # 只在候选串覆盖本轮剩余输出（含 EOG）时投机：所有发出的 token
            # 都必须与候选逐位核对过，不能直接信任未对照的 bonus 预测。
            plan = None
            if self.cpu.eog(draft[-1][0]):
                d = len(draft)
                if self.tail_min <= d <= self.max_batch:
                    plan = draft
            elif len(draft) >= remaining and self.tail_min <= remaining <= self.max_batch:
                plan = draft[:remaining]

            if plan is None:
                # 不能收尾的候选不验证、不保存快照，直接逐 token 生成。
                skipped_calls += 1
                skipped_tokens += len(draft)
                pending = self.cpu.feed([pending], feed_pos)
                feed_pos += 1
                single_feeds += 1
                continue

            tokens = [item[0] for item in plan]
            for _, order in plan:
                order_hist[str(order)] = order_hist.get(str(order), 0) + 1
            proposed += len(tokens)
            # 输入 pending + 候选前 n-1 个 token，得到 n 个预测；最后一个预测
            # 正是候选第 n 个 token 的逐位核对结果。
            ids = [pending] + tokens[:-1]
            batch_n = len(tokens)
            assert len(ids) == batch_n

            # 先在验证前保存快照；被拒时才有办法恢复正确的逐 token 状态。
            tick = clock()
            snapshot = self.cpu.save(self.cpu.size())
            snapshot_ns += clock() - tick
            snapshot_calls += 1

            tick = clock()
            preds = self.cpu.predict_many(ids, feed_pos)
            verify_ns += clock() - tick
            verify_calls += 1
            verify_tokens += len(ids)

            matched = 0
            while matched < batch_n and preds[matched] == tokens[matched]:
                matched += 1
            batch_accepted += matched

            if matched == batch_n:
                # 全接受且恰好收尾：候选已逐位核对，可直接发出，本轮状态随后清空。
                accepted += matched
                verify_full += 1
                for tok in preds[:batch_n]:
                    emit_token(tok)
                    output.append(tok)
                    emitted += 1
                    direct_tokens += 1
                    if self.cpu.eog(tok) or emitted >= limit:
                        break
                break

            # 批量验证被拒：恢复快照，用逐 token 前向确认已接受部分并取下一 token。
            verify_reject += 1
            tick = clock()
            self.cpu.restore(snapshot, feed_pos)
            restore_ns += clock() - tick

            pos = feed_pos
            fed = pending
            acc = 0
            next_pending = None
            stopped = False
            for i in range(len(tokens)):
                tick = clock()
                nxt = self.cpu.feed([fed], pos)
                replay_ns += clock() - tick
                replay_tokens += 1
                pos += 1
                if nxt == tokens[i]:
                    acc += 1
                    tok = tokens[i]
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
                pending = next_pending
                feed_pos = pos
            else:
                # 逐 token 确认了全部候选，补取模型给出的下一 token。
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
            "f10_direct_tokens": direct_tokens,
            "f10_single_feeds": single_feeds,
            "f10_replay_tokens": replay_tokens,
            "f10_skipped_calls": skipped_calls,
            "f10_skipped_tokens": skipped_tokens,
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
