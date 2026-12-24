# F10 跨轮变阶语言模型辅助解码 · 第一版

课程仓库与题目说明见 [课程首页](https://git.nju.edu.cn/menson/iotproject/-/blob/main/README.md)。
本仓库在 `main` 分支保留第一版实现、边界测试与分析脚本；第二版改进后再补充对应提交号与对照结果。

## 第一版研究假设与实现

**假设**：巡检助手在同一网关连续处理多张工单时，前面各轮已经确认的输出中存在重复的 JSON 片段和短句。
仅用这些历史输出维护多阶 token 转移计数，在解码时提出候选并交给主模型逐位置核对，应能减少单请求解码的前向次数，
且冷启动没有统计时不应提出候选、也不应增加开销。

第一版做法（`solution/impl.py`）：

- **只从已确认输出更新**：每轮 `decode` 结束后，把该轮实际发出的全部 token（含可能的 EOG）加入 1–4 阶转移计数；
  不读取、不索引本轮输入或历史输入，也不解析 JSON。
- **变阶与回退**：`VariableOrderTable.predict` 按当前输出前缀从最高阶（默认 4）向 1 阶查找；某一阶要满足
  支持次数 ≥ `F10_MIN_SUPPORT`（默认 4）、最高票占比 ≥ `F10_MIN_CONF`（默认 0.9）且无并列才采用，
  否则视为证据不足退到更短阶；全部不满足时停止提出候选（默认单次最多 `F10_DRAFT_LEN=6` 个）。
  公开集目标任务实际使用了 4 阶 48 次、1 阶 8 次、2 阶 7 次、3 阶 5 次，回退路径确实被触发。
- **固定上限与过期淘汰**：计数表是固定容量 arena（默认最多 256 KiB），整块通过 `Session.reserve/release`
  计入缓存限额 `B`，与前缀快照共用账目；表内按最近使用顺序淘汰过期节点，节点与计数按字节记账。
  公开集 48 轮后占 62,544 B、1092 个节点，未触发淘汰。
- **候选核对与状态恢复**：用 `cpu.predict_many` 一次核对“当前 pending + 最多 6 个候选”，记录批量接受数、
  验证耗时和快照开销；随后恢复验证前快照，用逐 token `cpu.feed` 依次确认候选并发出 token。
  实测发现本课程版 Qwen4 模型含循环层、稀疏注意力与 PLE 卷积状态，一次处理多个 token 的前向虽然即时预测正确，
  但后续逐 token 前向的状态会与基线漂移（例如请求 13 第 10 个 token 起偏离参考），因此第一版选择恢复快照后
  逐 token 重放确认，保证与无缓存参考逐 token 一致。重放的 feed 次数恰好等于基线生成这些 token 所需的 feed 次数，
  额外开销来自批量验证、快照保存和恢复。
- **短输入门控**：输入超过 `F10_MAX_INPUT`（默认 512 个 token）时不做投机，避免长日志工单上保存/恢复大状态快照。
- **对照开关**：`F10_MODE=adaptive`（默认）/`fixed`（固定阶，`F10_FIXED_ORDER` 默认 2）/`off`（关闭改动）；
  其余参数见 `solution/impl.py` 顶部说明。

## 提交号

- 第一版实现：`b79fadb15d7586ad9f521c743c13f695df27ea1e`
  （`F10 第一版：逐 token 重放保证输出一致，补充批量前向漂移边界测试`）
- 第二版：待后续提交后补充。

## 运行与测试命令

在仓库根目录执行，正式实验使用 Qwen4-35B-A3B Q4_K_M 三个分片：

```sh
export MODEL="$HOME/models/qwen/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"

# 接口与固定文件自检
python3 framework --verify

# 无权重演练与边界测试（9 项，含批量前向漂移恢复）
env -u MODEL python3 framework --quick --threads 2
python3 framework --demo
python3 solution/test_f10.py

# 第一版完整对照实验（8 线程，自动标定 S，跑 2S/4S 的 starter/off/on）
python3 framework --threads 8 --out results/dev-v1

# 查看逐轮/分组指标（冷启动、后续轮次接受率、表大小、每 token 耗时）
python3 solution/analyze_f10.py results/dev-v1
```

关闭关键改动和固定阶对照（与 `off` 逐 token 基线使用相同模型、线程、输入和容量）：

```sh
# 关闭投机，仍走本实现入口（结果应与 off 一致）
F10_MODE=off python3 framework --threads 8 --out results/dev-v1-off

# 固定阶对照：只用 F10_FIXED_ORDER 阶，不向短阶回退
F10_MODE=fixed F10_FIXED_ORDER=2 python3 framework --threads 8 --out results/dev-v1-fixed2
```

固定阶对照也可以复用 `dev-v1` 的 `reference.json` 与 `S`，只重跑 `on`：

```sh
S=$(python3 -c 'import json; print(json.load(open("results/dev-v1/reference.json"))["summary"]["largest"])')
AIOT_PROFILE=results/dev-v1-fixed2-phases.json \
F10_MODE=fixed F10_FIXED_ORDER=2 \
python3 framework/check.py framework/dev.jsonl results/dev-v1-fixed2-2S.json "$MODEL" 8 "$((2*S))" on \
  --ref results/dev-v1/reference.json
```

## 第一版验证结果

**正式实验**：模型 Qwen4-35B-A3B-Q4_K_M，8 线程，`S = 106,375,820 B`，
结果在 `results/dev-v1/`（提交 `b79fadb1`），2S/4S 的 48 轮输出全部与无缓存参考逐 token 一致。

| 限额 | 实现 | 任务中位耗时（ms） | 首 token P95（ms） | TPOT（ms） | 总耗时（ms） | 峰值（B） | 输出 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2S | starter | 27090.5 | 23834.0 | 69.65 | 312571.7 | 212021412 | 通过 |
| 2S | off | 26957.4 | 22009.1 | 67.69 | 303232.7 | 212021412 | 通过 |
| 2S | on | 27944.2 | 21519.6 | 73.17 | 301300.4 | 212283556 | 通过 |
| 4S | starter | 26769.0 | 20911.1 | 65.77 | 305864.6 | 390558620 | 通过 |
| 4S | off | 27339.2 | 21115.0 | 67.63 | 299571.4 | 390558620 | 通过 |
| 4S | on | 30269.4 | 25540.7 | 83.48 | 338781.9 | 390820764 | 通过 |

**接受率与表大小（`solution/analyze_f10.py`，2S；4S 接受统计相同）**：

| 分组 | 轮数 | 提出 | 接受 | 接受率 | 批量接受 | 验证调用 | 拒绝调用 | 重放 token | 表最大 B | 解码 ms/token（off→on） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 目标请求 0–5、12–17、24–29、36–41 | 24 | 68 | 68 | 1.000 | 68 | 21 | 0 | 88 | 57064 | 63.89 → 71.32 |
| 冷启动（任务 1） | 6 | 0 | 0 | — | 0 | 0 | 0 | 0 | 13928 | — |
| 后续目标（任务 3/5/7） | 18 | 68 | 68 | 1.000 | 68 | 21 | 0 | 88 | 57064 | 66.88 → 71.65 |
| 全部 48 轮 | 48 | 98 | 91 | 0.929 | 91 | 32 | 4 | 122 | 62544 | 63.42 → 68.65 |

**逐轮核对要点**：

- **冷启动**：任务 1（id 0–5）没有满足支持次数的高阶/低阶上下文，0 提案、0 验证调用，输出与 off 一致；
  表从空增长到 13,928 B。
- **后续轮次**：任务 3/5/7 的 10 个轮次（id 13–15、17、26、29、36、38、39、41）共提出 68 个候选，
  全部被主模型确认（批量接受与逐 token 确认一致）；目标请求中没有拒绝。
- **变阶**：目标请求中 4 阶命中 48 个 token，证据不足时退到 1/2/3 阶分别命中 8/7/5 个 token。
- **表大小与淘汰**：48 轮后表占用 62,544 B（arena 262,144 B，1092 节点，0 次淘汰）；2S 峰值比 off 多 262,144 B，
  仍在预算内。
- **验证开销**：目标请求的 2S 分段计时中，批量验证 2,747 ms、快照保存 892 ms、恢复 156 ms，合计约 3.8 s；
  逐 token 重放 88 次（5,957 ms）恰好等于基线对应 feed 次数，不是额外前向。目标请求解码 ms/token 从 63.89
  升到 71.32（约 +11.6%），主要来自批量验证与整状态快照保存。
- **总耗时说明**：2S 下 on/off 总耗时接近（301.3 s vs 303.2 s，受预填充波动影响）；4S 下 on 明显偏慢（338.8 s vs
  299.6 s），但无投机的冷启动任务 1 在 4S 也慢约 15%，判断主要受机器波动影响；以分段计时和接受率结论为主。
- **第一版结论**：跨轮变阶计数在后续轮次能达到 100% 接受率且表很小，冷启动零开销；但本模型批量前向会扰动循环状态，
  为保持逐 token 一致必须恢复快照并逐 token 重放，验证与快照开销抵消了潜在收益，第一版整体没有加速。
  第二版需要围绕“避免整状态快照/减少批量验证开销/只在可安全覆盖本轮末尾或状态等价处批量”等方向改进。

**固定阶对照（`F10_MODE=fixed F10_FIXED_ORDER=2`，同参考与容量）**：

| 模式 | 目标提出/接受 | 接受率 | 验证调用 | 目标表最大 B | 目标解码 ms/token（2S/4S） |
| --- | ---: | ---: | ---: | ---: | --- |
| adaptive（默认，1–4 阶变阶回退） | 68 / 68 | 1.000 | 21 | 57064 | 71.32 / 81.53 |
| fixed（只固定 2 阶，`F10_FIXED_ORDER=2`） | 58 / 58 | 1.000 | 18 | 18824 | 76.01 / 74.08 |

固定二阶在 2S/4S 下 48 轮输出同样全部通过；全部 48 轮提出 81、接受 79（接受率 0.975）、1 个拒绝调用，
表最大 20,192 B。相同阈值下变阶回退在目标请求上多确认 10 个候选（68 vs 58），且全部保持主模型确认；
固定阶表更小但捕获的重复片段更少。两者第一版的验证+快照开销都使目标请求解码阶段慢于 off，
总耗时比值受共享机器的波动影响明显（例如 4S 下无投机的冷启动任务 1 也偏慢），因此以接受率、表大小和分段计时为主。

## 指标查看位置

- `results/dev-v1/summary.md`：模型、提交号、线程数、`S`、2S/4S 下 `starter/off/on` 的总耗时、P95、TPOT、峰值和输出是否通过。
- `results/dev-v1/off-2S.json`、`on-2S.json`（及 `4S`）：逐请求 `records` 的 token、`reused`、`elapsed_ms`、`peak`，按任务汇总的 `tasks`。
- `results/dev-v1/on-2S-phases.json`（及 `4S`）：逐轮 `decode_ns`、`prefill_ns`、`save_ns`、`restore_ns`，以及 `metrics` 中的 F10 字段：
  `f10_proposed` / `f10_accepted` / `f10_batch_accepted` / `f10_rejected` / `f10_verify_calls` /
  `f10_verify_reject_calls` / `f10_verify_ns` / `f10_snapshot_ns` / `f10_snapshot_calls` / `f10_rollback_ns` /
  `f10_replay_ns` / `f10_replay_tokens` / `f10_single_feeds` / `f10_table_bytes` / `f10_table_entries` /
  `f10_table_arena` / `f10_table_evictions` / `f10_order_1..4` 等。
- `python3 solution/analyze_f10.py results/dev-v1`：按目标请求、冷启动任务 1、后续任务 3/5/7 分组统计接受率、
  批量接受、表最大字节数、解码 ms/token 和 off/on 耗时。

## 边界测试覆盖

`solution/test_f10.py` 用确定性模拟主模型运行 9 项测试（无需模型权重）：

全部接受并重放、部分拒绝与首次拒绝、EOG 与上限截断、变阶回退与固定阶不退化、支持次数不足回退、
并列证据不足、表容量 LRU 淘汰、冷启动与关闭改动、长输入门控、极小预算不投机与记账，
以及“批量前向返回不可信预测并扰动状态时，恢复快照+逐 token 重放仍产出参考输出”的漂移边界测试。
