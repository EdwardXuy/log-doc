# Kimi-K3 NPU Nightly 专题报告：decode 性能大幅劣化 与 gpqa 耗时增长 / 启动失败

- 汇报对象：开发 / 主管
- 汇报日期：2026-12-28
- 范围：Kimi-K3 W4A8 32P（4 节点 mix 部署）两个 nightly 用例
  - perf：`test_npu_kimi_k3_w4a8_32p_mix_in128k_out1k_decode_prefix`（下称 decode 用例）
  - accuracy：`test_npu_kimi_k3_w4a8_32p_gpqa`（下称 gpqa 用例，内含精度评测 + L2/L3 命中率基准两个测试方法）
- 焦点 job：
  - decode：https://github.com/sgl-project/sglang/actions/runs/51972598113/job/160976983165 （12-27，FAIL）
  - gpqa：https://github.com/sgl-project/sglang/actions/runs/51972598113/job/160890176589 （12-27，OK 但耗时 214min）
- 结论时效：截至 2026-12-28  nightly（run 52134850847）
- 证据来源：两焦点 job 及近 6 天共 9 个 job 的 CI 日志 + 4 个服务器日志 artifact（已下载解压，见附录）

---

## 一、结论摘要

| 项目 | 结论 |
|---|---|
| decode 劣化直接原因 | **DSpark 投机解码 accept length 从 ~3–6 崩塌到 ~1.0–1.2**（accept rate ≈ 0.00–0.02），单请求 decode 吞吐从 30–70 tok/s 跌到 12–13 tok/s，TPOT 从 ~28–32ms 涨到 74–85ms |
| decode 劣化起始日 | **12-27**（head `5e7e60ed`）；12-26 accept 仍正常（4.7 等），12-28 持续崩塌 → 是**持续性代码回归**，不是环境抖动 |
| retry 是否生效 | **生效了**。harness 执行了 attempt 1/2 与 2/2，两次都跑完基准；但两次 attempt 复用同一个已劣化的 server 进程，持续性劣化无法靠重试救回 |
| 叠加变化（12-26 起） | 权重阶段 HBM 占用 **32.85 → 35.45 GB（+2.6GB）**，加载时长 ~990–1060s → 1431–1471s，**KV cache 容量 183296 → 138368 tokens（-24.5%）**；该变化与 accept 崩塌是**两个独立问题**（12-26 只有前者） |
| gpqa 近日精度 | **无精度失败**。12-24/25/26 gsm8k 99% / 98.5% / 98.48%；12-27 gpqa_diamond 93.9%（阈值 90.975%）；12-28 是**启动期崩溃**，没跑到评测 |
| gpqa 耗时增长拆解 | ① 周日按设计轮换 gpqa_diamond（长推理，平均输出 ~7500 tokens），评测本身 ~67min，周一~周六 gsm8k 仅 ~6–8min；② 12-26 起加载 +400s 且 KV 缩水 24.5%，拖慢用例内第二个方法 hit-rate 基准（+34min）；③ 12-27 accept 崩塌再拖慢 hit-rate（+11min）。**evalscope 精度评测本身没有变慢**（12-20 周日 4014s vs 12-27 周日 4008s） |
| gpqa 12-28 失败根因 | **节点间权重加载时差超过 480s 加载后屏障超时**：node-0 加载 881s 完成后进入 WeightCache coordinator `sync_ranks` monitoredBarrier（timeout=480s），node-1/node-3 23 分钟后仍在加载；05:49:13 + 480s = 05:57:13 屏障准时超时，rank 0 退出（-9），其余 rank gloo recv 报错，全部 scheduler 崩溃 |
| 与“加载波动增大”的关系 | 用户观察部分成立：加载确实变慢且节点间方差变大（12-28 node-0 881s vs node-1/3 >1400s），但 gpqa 总耗时增长的大头是**数据集轮换 + KV 缩水 + accept 崩塌**，加载只贡献 ~7–8min |

**三句话：**

1. decode 用例不是“门槛 flaky”了：12-27 起 DSpark draft 几乎完全不被 target 接受（accept rate ~0.01），吞吐腰斩再腰斩，两次 attempt 都稳定复现，属于确定性回归。
2. 12-26 起还有另一个独立回归：权重阶段多占 2.6GB HBM → KV 容量缩水 24.5% → 加载变慢、长上下文排队加重；它先于 accept 崩塌一天出现，两者候选 PR 窗口不同。
3. gpqa 的“耗时突增”一半是周日 gpqa_diamond 轮换的设计行为（上周日 12-20 也要 174min），另一半是上述两个回归叠加；12-28 的失败则是加载节点间时差撞上了 WeightCache 的 480s 加载后屏障。

---

## 二、decode 用例：配置、门槛与重试机制

### 2.1 用例配置

- 部署：4 节点 mix，dp4 / tp64，W4A8，DSpark 投机解码（gamma 7，`verify_num_draft_tokens=8`，`query_token_num=7`，`sample_from_anchor=True`，`mask_token_id=163824`，VanillaMarkov）。
- 基准负载：input 131072 / output 1024，4 prompts，并发 4，repeat 0.99（decode-prefix 场景）。
- 门槛（[test_npu_kimi_k3_w4a8_32p_mix_in128k_out1k_decode_prefix.py](file:///D:/debug-sgl-sglang/sglang-Ascend/test/registered/npu/performance/kimi_k3/test_npu_kimi_k3_w4a8_32p_mix_in128k_out1k_decode_prefix.py)：`tpot=30.0`、`output_token_throughput=100.0`）：
  - mean TPOT ≤ 30 + 1 = **31 ms**
  - total tps ≥ 100 × 0.98 = **98 tok/s**
  - 断言逻辑在 `python/sglang/test/ascend/e2e/test_npu_performance_utils.py` 的 `assert_metrics`。

### 2.2 重试机制：生效，但救不了持续性劣化

12-27 CI 日志（job 160976983165）明确记录：

```text
13:55:37 INFO - Executing test attempt 1/2
14:11:05 INFO - Extracted mean_tpot: 81.4 ms / total_tps: 45.0059 token/s
14:11:05 INFO - Executing test attempt 2/2
14:14:51 INFO - Extracted mean_tpot: 74.1 ms / total_tps: 50.8748 token/s
→ Exception: The test result was FAILED!
```

- 两次 attempt **都真实执行**（不是没触发重试）。
- attempt 2 在 attempt 1 结束后 ~4 分钟就出结果，**复用同一个 server 进程**，只重跑基准请求。
- 劣化源是 server 内部投机解码路径的确定性回归，重启基准请求无法恢复 → 两次 attempt 指标几乎一样（tpot 81.4/74.1，tps 45.0/50.9），重试机制对这类问题无效。
- 对比 12-26：a1 tpot 38.7 / tps 78.79，a2 tpot 27.7 / **tps 97.43 < 98**，只差 0.57 tok/s，属于门槛边缘 flaky；12-27/28 则是远离门槛的确定性失败，性质不同。

---

## 三、decode 用例逐日趋势（12-23 ~ 12-28）

| 日期 | run / job | head | 加载(s) | 权重HBM(GB) | accept len | attempt1 tpot(ms)/tps | attempt2 tpot(ms)/tps | 结果 | job时长 |
|---|---|---|---|---|---|---|---|---|---|
| 12-23 | [51104596975](https://github.com/sgl-project/sglang/actions/runs/51104596975) / [158119965907](https://github.com/sgl-project/sglang/actions/runs/51104596975/job/158119965907) | — | 990 | 32.85 | 2.6–6.25 | 32 / 79.9 | 28.1 / 92.6 | FAIL（门槛边缘） | — |
| 12-24 | [51377200404](https://github.com/sgl-project/sglang/actions/runs/51377200404) / [159149793398](https://github.com/sgl-project/sglang/actions/runs/51377200404/job/159149793398) | — | 987.9 | 32.85 | 正常 | — | — | OK | 53.4min |
| 12-25 | [51621171189](https://github.com/sgl-project/sglang/actions/runs/51621171189) / [159769044770](https://github.com/sgl-project/sglang/actions/runs/51621171189/job/159769044770) | `6512f42f` | 1024.9 | 32.85 | 正常 | — | — | OK | 50.8min |
| 12-26 | [51811787384](https://github.com/sgl-project/sglang/actions/runs/51811787384) / [160389374318](https://github.com/sgl-project/sglang/actions/runs/51811787384/job/160389374318) | `29b0d26f` | **1452** | **35.45** | 4.7/4.75/3.75/4.33/4.5/2.02（正常） | 38.7 / 78.79 | 27.7 / **97.43** | FAIL（差 0.57） | 74.3min |
| 12-27 | [51972598113](https://github.com/sgl-project/sglang/actions/runs/51972598113) / [160976983165](https://github.com/sgl-project/sglang/actions/runs/51972598113/job/160976983165) | `5e7e60ed` | **1471** | **35.45** | **1.0–1.2（崩塌）** | **81.4 / 45.0** | **74.1 / 50.87** | FAIL（严重） | 60.8min |
| 12-28 | [52134850847](https://github.com/sgl-project/sglang/actions/runs/52134850847) / [161365501311](https://github.com/sgl-project/sglang/actions/runs/52134850847/job/161365501311) | `699b344f` | 900.7 | **35.45** | **1.0–1.15（崩塌）** | **82.0 / 45.10** | **74.2 / 50.92** | FAIL（严重） | 51.2min |

趋势解读：

- **12-26 出现第一个拐点**：加载 +430s、权重 HBM +2.6GB，但 accept 仍正常；失败只是门槛边缘（97.43 < 98）。
- **12-27 出现第二个拐点**：accept 崩塌，tpot/tps 远离门槛；12-28 完全复现（指标几乎逐位一致：82.0/45.10、74.2/50.92），确认是确定性回归。
- 12-28 加载回落到 900s，说明**加载时长有环境波动成分（NFS）**，但 35.45GB 的 HBM 占用三天恒定，是代码侧变化。

---

## 四、decode 根因分析：DSpark accept 崩塌

### 4.1 服务器日志证据（12-27 / 12-28 node-0）

12-28 decode CI 日志中 Decode batch 行（12-27 artifact 内 node-0 日志同形态）：

```text
Decode batch, #running-req: 1, #full token: 131456, full token usage: 0.56,
  mamba num: 4, mamba usage: 0.07,
  accept len: 1.07, accept rate: 0.01, npu graph: True,
  gen throughput (token/s): 12.52, #queue-req: 0
```

- accept len 持续 1.00–1.15，accept rate 0.00–0.02 → **draft 的 7 个猜测 token 几乎一个都不被接受**，每步只产出 bonus token，投机解码退化为逐 token 解码还多付 verify 开销。
- 单请求 gen throughput 12–13 tok/s（健康日 30–70 tok/s）→ TPOT ≈ 77–85ms。
- `npu graph: True`，且 target verify / draft 图捕获均成功（12-27 target ~152s、draft ~2s）→ **不是图捕获失败或 eager 回退问题**。

### 4.2 排除项

| 假设 | 证据 | 结论 |
|---|---|---|
| 图捕获/eager 问题 | `npu graph: True`，capture 正常完成 | 排除 |
| DSpark 初始化参数变化 | 12-26 与 12-27 的 gamma/verify_num_draft_tokens/query_token_num/sample_from_anchor/mask_token_id 完全一致 | 排除 |
| checkpoint 结构变化 | 两日加载 shards 均为 351 | 排除 |
| draft 模型权重内存变化 | draft mem 0.88GB(12-25) → 0.84GB(12-26)，但 12-26 accept 仍正常 | 与崩塌无直接因果（变化早于崩塌一天） |
| 环境偶发 | 12-27 与 12-28 两天、两次 attempt 指标几乎逐位一致 | 排除，确定性回归 |

### 4.3 定位结论

直接原因 = **draft 与 target 的一致性被破坏**（draft 输出分布与 target 验证结果几乎完全不相交，accept rate ~0.01）。可能机制：

1. draft 前向输入/位置编码/mask 构造错误（draft 看到的上下文与 target 不一致）；
2. verify 阶段的采样/mask 对齐错误（target 侧把本来正确的 draft token 判拒）；
3. draft 权重加载/替换错误（draft 实际跑的不是训练好的权重）。

回归落在 **12-26 head `29b0d26f` → 12-27 head `5e7e60ed`** 的 commit 窗口内（见 §6.2）。

---

## 五、gpqa 用例结构：为什么“耗时”不能只看一个数字

gpqa job 的 `Run test` 步骤串行执行**两个测试方法**（12-27 CI 日志可见）：

1. `test_npu_kimi_k3_w4a8_32p_gpqa`：evalscope 精度评测。
   - **数据集按星期轮换**（`.github/workflows/nightly-test-npu.yml`，#54020 于 11-30 引入）：周一~周六 `gsm8k`（截断 200 样本），**周日 `gpqa_diamond`**（198 题，`reasoning_effort=max`，平均输出 ~7500 tokens）。
   - 阈值：gpqa_diamond baseline 0.935，容差 5 题 → **0.90975**；gsm8k baseline 0.92，容差 3 题 → 0.905。`max_retries=1`（gpqa 数据集最多 3 次）。
2. `test_npu_kimi_k3_w4a8_32p_l2_host_l3_storage_hit_rate`：`sglang.benchmark.server_traffic` 基准。
   - 128 prompts，共享 57600-token 系统前缀 + 6399-token 问题（~64k 上下文），output 1024，并发 32，warmup 16，temperature 0。
   - 该方法是**长上下文 + 高并发**负载，对 KV 容量和 decode 速度极其敏感，是耗时波动的主要来源。

12-27 时间轴（node-0 本地时间 UTC+8，与 CI 的 UTC 时间戳差 8h）：

```text
09:05:40  Load weight begin
09:30:10  Load weight end（1469.75s，mem usage=35.45GB）
09:30:30  KV Cache is allocated（#tokens: 138368，3.57GB）
09:30:32→09:31:51  Capture target verify NPU graph（78.9s）
09:35:43→10:42:33  evalscope gpqa_diamond 评测（4008s ≈ 66.8min，198 题，93.9%）
10:42:35→12:30  hit-rate server_traffic 基准（6332s ≈ 105.5min）
```

（artifact 中另有 3 个 10:04 的小型 eval 目录，是命中率探测脚本访问错误 API 地址产生的 404 记录，几秒内结束，不影响耗时。）

---

## 六、gpqa 逐日趋势与耗时拆解

### 6.1 逐日数据

| 日期(北京) | 星期/数据集 | run / job | 加载(s) | 权重HBM(GB) | KV tokens | 精度评测 | 精度 | hit-rate基准(s) | accept | 输出tps | job时长 | 结果 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 12-20 | 日 / gpqa_diamond | [50508769333](https://github.com/sgl-project/sglang/actions/runs/50508769333) / [156065654649](https://github.com/sgl-project/sglang/actions/runs/50508769333/job/156065654649) | 1001 | 32.85 | 183936 | 66.9min | 91.9% ✓ | 4131 | 2.21 | — | **174.1min** | OK |
| 12-24 | 四 / gsm8k | [51377200404](https://github.com/sgl-project/sglang/actions/runs/51377200404) / [159149791367](https://github.com/sgl-project/sglang/actions/runs/51377200404/job/159149791367) | 1030 | 32.85 | ~183k | 7.5min | 99% ✓ | 3276 | 2.24 | 40.0 | 97.9min | OK |
| 12-25 | 五 / gsm8k | [51621171189](https://github.com/sgl-project/sglang/actions/runs/51621171189) / [159703633415](https://github.com/sgl-project/sglang/actions/runs/51621171189/job/159703633415) | 1058.7 | 32.85 | 183296 | 5.5min | 98.5% ✓ | 3679 | 2.18 | 35.6 | 106.3min | OK |
| 12-26 | 六 / gsm8k | [51811787384](https://github.com/sgl-project/sglang/actions/runs/51811787384) / [160310876268](https://github.com/sgl-project/sglang/actions/runs/51811787384/job/160310876268) | **1431** | **35.45** | **138368** | 8.3min | 98.48% ✓ | **5715** | 2.12 | 22.9 | **159.5min** | OK |
| 12-27 | 日 / gpqa_diamond | [51972598113](https://github.com/sgl-project/sglang/actions/runs/51972598113) / [160890176589](https://github.com/sgl-project/sglang/actions/runs/51972598113/job/160890176589) | **1470** | **35.45** | **138368** | 66.8min | 93.9% ✓ | **6332** | **1.29** | 20.7 | **214.3min** | OK |
| 12-28 | 一 / gsm8k | [52134850847](https://github.com/sgl-project/sglang/actions/runs/52134850847) / [161336051410](https://github.com/sgl-project/sglang/actions/runs/52134850847/job/161336051410) | node-0 881；node-1/3 >1400 未完成 | 35.45 | — | 未执行 | — | 未执行 | — | — | 33.2min | **FAIL（启动崩溃）** |

### 6.2 耗时增长拆解（回答“为什么突然变慢”）

**(a) 周日 gpqa_diamond 轮换是设计行为，不是回归。**
上周日 12-20 同样跑 gpqa_diamond，job 也要 174min。gsm8k（200 样本、短输出）评测只要 5–8min，而 gpqa_diamond 开 `reasoning_effort=max` 后平均输出 7534 tokens、平均时延 468s/题，评测 ~67min。因此“周日比平日多 ~1h”每周都会发生。

**(b) 同条件对比（周日 vs 周日）：174.1 → 214.3min，+40min，这才是真实回归量。**

| 增量来源 | 12-20 → 12-27 | 说明 |
|---|---|---|
| 权重加载 | 1001s → 1470s（**+7.8min**） | 与 decode 同源（§6.3 窗口 A） |
| hit-rate 基准 | 4131s → 6332s（**+36.7min**） | KV 容量 -24.5% 加重排队 + accept 2.21 → 1.29 |
| evalscope 评测 | 4014s → 4008s（**≈0**） | 评测本身没变慢 |

**(c) 平日对比（gsm8k vs gsm8k）：12-25 106.3 → 12-26 159.5min，+53min。**
加载 +6.2min；hit-rate 基准 3679 → 5715s（+34min），此时 accept 仍 2.12 基本正常，变慢主因是 **KV 容量 183296 → 138368（-24.5%）**：64k 上下文 × 并发 32 的负载在更小的 KV 池里排队/抢占加重（Mean TTFT 656s → 1044s，输出 tps 35.6 → 22.9）。

**(d) 为什么精度评测本身没变慢？**
gpqa_diamond 是自由推理文本（temperature 1、top_p 0.95），健康日 accept 本来就低：12-20 评测 TPOT 59ms、12-27 52.5ms，几乎一样。**accept 崩塌主要打击“高重复/共享前缀”负载**（decode-prefix repeat 0.99：4.7 → 1.0；hit-rate 共享前缀：2.2 → 1.29），对本来就低 accept 的评测负载影响很小。这也解释了为什么 gpqa 精度没失败、decode 用例却崩了。

### 6.3 两个叠加回归的 commit 窗口（供二分）

本地 clone `D:\debug-sgl-sglang\sglang-Ascend`（upstream/main 已 fetch）。

**窗口 A：12-25 `6512f42f` → 12-26 `29b0d26f`（HBM +2.6GB / 加载变慢 / KV 缩水）**

| commit | PR | 嫌疑点 |
|---|---|---|
| `29b0d26f62` | #61433 mem_cache: DSA IndexPool ring full allocation | **首选**：预分配完整 ring，直接解释权重阶段 HBM +2.6GB、KV 池被挤小 |
| `cc617d8638` | #50376 model_loader: return replaced weights to device | 替换权重回迁设备，可能增加驻留显存/加载耗时 |
| `862998eb0f` | #52503 kimi_k3: capture prefix stream for DSpark drafts | draft mem 0.88→0.84GB、draft 加载 6s→11s 在此窗口；但 12-26 accept 正常，与崩塌无直接因果 |
| `cd38544cc2` | #58016 spec: centralize platform checks | 投机解码平台分支重构，需确认 NPU 路径等价 |

**窗口 B：12-26 `29b0d26f` → 12-27 `5e7e60ed`（accept 崩塌）**

| commit | PR | 嫌疑点 |
|---|---|---|
| `5e7e60ed1a` | #61879 layers: unify native/training-free decoder loop | **HEAD**，统一 decoder 循环，可能改变 draft/verify 的层执行路径 |
| `171b7782d7` | #61465 spec: move HiCacheDraftPlan, slim BaseSpecWorker | 直接改动投机解码 draft 计划/worker 结构 |
| `53336f0fbc` | #53405 sampling: bounded top-p masks align prefill rows | 采样 mask 与 prefill 行对齐，可能破坏 verify 判定 |
| `f0c5bd848a` | #55067 [NPU] kimi-k3 KDA DWDP prefill CANN VMM | NPU prefill 路径改动；prefill KV 状态不一致会直接表现为 accept 崩塌 |
| `11d32700a8` / `02767951e2` | #61214 / #39250 quantization compressed-tensors W4A8 FP8 mixed MoE / ignored_layers | W4A8 量化路径变化，可能改变 target/draft 数值一致性 |
| `c7cb00f0f8` | #59017 KimiK3Detector.finish parser | 嫌疑较低（解析层） |

注意：加载时长在 12-28 回落到 881–900s（node-0），说明加载耗时含 NFS 环境波动成分；但 **35.45GB HBM 与 138368 KV tokens 三天恒定**，窗口 A 的显存回归是确定性的。

---

## 七、gpqa 12-28 失败根因：加载后屏障超时（非精度、非 OOM 证据）

### 7.1 现象

job [161336051410](https://github.com/sgl-project/sglang/actions/runs/52134850847/job/161336051410) 仅跑 33.2min，服务未拉起，评测未执行。CI 日志：

```text
05:57:13 [rank1]: RuntimeError: [1] is setting up NCCL communicator and retrieving
         ncclComm_t from ProcessGroupNCCL, but got error: monitoredBarrier: received
         errors while waiting for send/recv from rank 0
05:57:13 Scheduler 0 exited with code -9
05:57:13 ... Scheduler 1~15 相继退出
→ Exception: The test result was FAILED!（monitor_pod_logs）
```

### 7.2 证据链（四节点服务器日志 artifact 18003286776）

| 节点 | 加载开始 | 加载结束 | 耗时 |
|---|---|---|---|
| node-0 | 05:34:31 | **05:49:13** | **881s** |
| node-2 | 05:34:31 | 05:51:43–49 | 1032–1037s |
| node-1 | 05:34:31 | **日志截止 05:58:08 仍在加载**（"Unmapped vision weight" 阶段） | **>1417s** |
| node-3 | 05:34:31 | **日志截止 05:56:46 仍在加载** | **>1335s** |

- node-0 全部 16 个 rank 加载完成后进入 `ModelRunner.load_model`（model_runner.py:1746）末尾的 **WeightCache coordinator 加载后同步**：pyspy 栈显示 `sync_result → sync_ranks (weight_cache/coordinator.py:61) → dist.monitored_barrier → gloo waitRecv`，05:49:20 与 05:54:20 两次 watchdog dump 均在此处。
- 该屏障 `_LOAD_TIMEOUT = timedelta(seconds=480)`（`python/sglang/srt/weight_cache/coordinator.py`，#57978，12-18 合入；注释说明沿用 runner 原有加载后屏障的相同时限）。
- **05:49:13 + 480s = 05:57:13**，与其余 rank 报“waiting for send/recv from rank 0”的时刻**精确吻合**：node-1/node-3 迟迟不到，rank 0 屏障超时退出（-9），gloo 连接断开导致其余 rank 全部报错。
- node-2 pod 的 1 次 restart 发生在 05:57 之后，是 scheduler 崩溃的**结果**而非原因。
- 背景：NFS 共享盘 + checkpoint prefetch 启用（1384.40 GiB / ~1927 GiB available）。12-26 起加载整体变慢、节点间方差增大，使时差首次突破 480s。

### 7.3 结论

12-28 gpqa 失败 = **NFS 权重加载节点间时差（>500s）撞上 480s 加载后屏障**。这是加载变慢/波动增大（窗口 A + NFS 环境）的次生灾害，与精度无关。屏障机制本身（#57978）12-18 就在，此前未触发是因为加载时差没超过 480s。

---

## 八、排查方向（供开发实际定位）

### 8.1 decode accept 崩塌（P0）

1. **二分窗口 B**（`29b0d26f..5e7e60ed`，§6.3）：优先验证 `5e7e60ed1a`(#61879)、`171b7782d7`(#61465)、`53336f0fbc`(#53405)、`f0c5bd848a`(#55067)。复现负载：128k 输入 + repeat 0.99 的 decode-prefix，观察 `accept len` 即可，无需跑完整门槛。
2. **对照实验**：同一 checkpoint 下关闭投机解码（纯 target decode）确认 tpot 回到 ~28ms 量级；再单独跑 draft 模型对比其输出分布与 target 的 top-1 重合率，区分“draft 跑错”还是“verify 判错”。
3. 检查 draft 前向的输入构造（位置编码、mask、anchor 采样）与 verify 的 mask 行对齐在窗口 B 内是否被改动；NPU prefill VMM 路径（#55067）重点核对 KV/state 写入是否与 draft 读取一致。
4. 若二分确认 PR，回滚或修复后以 accept len ≥ 3、tpot ≤ 31ms、tps ≥ 98 验收。

### 8.2 HBM +2.6GB / KV 缩水 / 加载变慢（P1）

1. **二分窗口 A**（`6512f42f..29b0d26f`）：首选 #61433（DSA IndexPool ring full allocation）——确认 ring 预分配是否应按需/按容量上限裁剪；其次 #50376（replaced weights 回迁设备）。
2. 验收指标：权重阶段 `mem usage` 回到 32.85GB、KV `#tokens` 回到 ~183k、hit-rate 基准时长回到 ~3300–3700s。
3. **NFS 加载波动**：12-28 node-0 881s vs node-1/3 >1400s。排查 NFS 服务端带宽/元数据竞争、checkpoint prefetch（1384GiB）与其他 nightly job 的 IO 叠加；对比 `--no-weight-loader-prefetch-checkpoints` 的加载曲线；确认模型缓存目录近期是否被更新/重传。

### 8.3 gpqa 启动屏障超时（P1，次生）

1. 短期：评估把加载后屏障时限（`_LOAD_TIMEOUT=480s`）提高到覆盖最慢节点（如 900–1200s），或改为“等待最慢 rank 完成加载”的自适应策略，避免加载波动直接杀服务。
2. 根治依赖 8.2 的加载提速/降方差；同时在 CI 侧记录各节点加载耗时，超过阈值提前告警。
3. 复核 #57978 引入的 `sync_ranks` 在超时路径上的退出行为（rank 0 以 -9 退出、其余 rank 收到 gloo 错误），考虑超时时输出“哪些 rank 未到达”的诊断信息，缩短定位时间。

### 8.4 CI 观测建议

- 把 `accept len` / `accept rate` 纳入 decode 用例的显式断言或告警（当前只断言 tpot/tps，accept 崩塌要等到吞吐劣化才暴露）。
- gpqa 用例在报表中区分“数据集轮换（周日 gpqa_diamond）”与“真实回归”，避免每周日误报耗时突增；hit-rate 基准单独出趋势线。
- retry 机制对确定性回归无效（两次 attempt 复用同一 server），可考虑 attempt 间重启 server 以区分“进程态污染”与“代码回归”。

---

## 附录：证据索引

### A. GitHub job（完整 URL）

| 用例 | 日期 | URL |
|---|---|---|
| decode | 12-23 | https://github.com/sgl-project/sglang/actions/runs/51104596975/job/158119965907 |
| decode | 12-24 | https://github.com/sgl-project/sglang/actions/runs/51377200404/job/159149793398 |
| decode | 12-25 | https://github.com/sgl-project/sglang/actions/runs/51621171189/job/159769044770 |
| decode | 12-26 | https://github.com/sgl-project/sglang/actions/runs/51811787384/job/160389374318 |
| decode（焦点） | 12-27 | https://github.com/sgl-project/sglang/actions/runs/51972598113/job/160976983165 |
| decode | 12-28 | https://github.com/sgl-project/sglang/actions/runs/52134850847/job/161365501311 |
| gpqa | 12-20 | https://github.com/sgl-project/sglang/actions/runs/50508769333/job/156065654649 |
| gpqa | 12-24 | https://github.com/sgl-project/sglang/actions/runs/51377200404/job/159149791367 |
| gpqa | 12-25 | https://github.com/sgl-project/sglang/actions/runs/51621171189/job/159703633415 |
| gpqa | 12-26 | https://github.com/sgl-project/sglang/actions/runs/51811787384/job/160310876268 |
| gpqa（焦点） | 12-27 | https://github.com/sgl-project/sglang/actions/runs/51972598113/job/160890176589 |
| gpqa | 12-28 | https://github.com/sgl-project/sglang/actions/runs/52134850847/job/161336051410 |

### B. 本地证据文件

- CI 日志：`d:\debug-sgl-sglang\ci-logs\job<id>.log`（上表全部 job 已下载）
- 12-27 decode 服务器日志 artifact：[node-0 日志](file:///D:/debug-sgl-sglang/artifacts/17958877794/extracted/main-20261227-0005-51972598113-1/Nightly_Test_NPU--main-cann9.2.0-a3/perf/test_npu_kimi_k3_w4a8_32p_mix_in128k_out1k_decode_prefix/node_logs)
- 12-27 gpqa 服务器日志 artifact：[node-0 日志](file:///D:/debug-sgl-sglang/artifacts/17954404551/extracted/main-20261227-0005-51972598113-1/Nightly_Test_NPU--main-cann9.2.0-a3/accuracy/test_npu_kimi_k3_w4a8_32p_gpqa/node_logs/ascend-51972598113-3bcd521c-b2759987nzdubx82-sglang-node-0/ascend-51972598113-3bcd521c-b2759987nzdubx82-sglang-node-0.log)、[evalscope 日志](file:///D:/debug-sgl-sglang/artifacts/17954404551/extracted/main-20261227-0005-51972598113-1/Nightly_Test_NPU--main-cann9.2.0-a3/accuracy/test_npu_kimi_k3_w4a8_32p_gpqa/20261227_093543/logs/eval_log.log)、[hit-rate 基准结果](file:///D:/debug-sgl-sglang/artifacts/17954404551/extracted/main-20261227-0005-51972598113-1/Nightly_Test_NPU--main-cann9.2.0-a3/accuracy/test_npu_kimi_k3_w4a8_32p_gpqa/server_traffic_metrics.txt)
- 12-28 gpqa 四节点日志 artifact：[目录](file:///D:/debug-sgl-sglang/artifacts/18003286776/extracted/main-20261228-0005-52134850847-1/Nightly_Test_NPU--main-cann9.2.0-a3/accuracy/test_npu_kimi_k3_w4a8_32p_gpqa/node_logs)
- 12-28 decode artifact：[metrics.json](file:///D:/debug-sgl-sglang/artifacts/18007441677/extracted/main-20261228-0005-52134850847-1/Nightly_Test_NPU--main-cann9.2.0-a3/perf/test_npu_kimi_k3_w4a8_32p_mix_in128k_out1k_decode_prefix/metrics.json)
- 12-23 decode baseline artifact：`D:\debug-sgl-sglang\run51104596975-artifact\extracted\`
- 代码 clone：`D:\debug-sgl-sglang\sglang-Ascend`（upstream/main 已 fetch，用于 commit 窗口与阈值逻辑核对）

### C. 关键代码位置

- 门槛断言：`python/sglang/test/ascend/e2e/test_npu_performance_utils.py` `assert_metrics`（tpot +1ms 容差、tps ×0.98）
- 精度阈值：`python/sglang/test/ascend/e2e/test_npu_accuracy_utils.py`（gpqa_diamond 容差 5/198 题、gsm8k 容差 3/200、`MAX_RETRY_COUNT=3`、gsm8k 截断 200 样本）
- 数据集轮换：`.github/workflows/nightly-test-npu.yml`（周一~周六 gsm8k、周日 gpqa_diamond，#54020）
- 加载后屏障：`python/sglang/srt/weight_cache/coordinator.py` `sync_ranks` / `_LOAD_TIMEOUT=480s`（#57978）