# MiMo-V2.5-W8A8 B060 / B050 对照报告（A3-8 GSM8K）

- 日期：2026-12-01
- 模型：`solinliu/MiMo-V2.5-W8A8`（权重缓存：`/root/.cache/modelscope/hub/models/solinliu/MiMo-V2___5-W8A8`）
- 用例：`test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py`
- 验证 PR：https://github.com/Ascend/sglang/pull/1483 （TEMP 验证分支 `ci/sr1-sr3-validation`）
- 目的：定位 MiMo GSM8K 在 B060 上的 device error，并用 B050 做镜像对照

---

## 1. 结论摘要

| 镜像 | 节点 | 结果 | 说明 |
|---|---|---|---|
| B060 | `...-runner-6w2x8` | FAIL | 先出现 HCCL `Bind_IP_Port` 端口冲突，随后 `507035 aivec error` |
| B060 | `...-runner-r7svg` | FAIL | 加 `HCCL_IF_BASE_PORT=16000` + 清理进程后，端口错误消失；仍 `507057 SUSPECT REMOTE ERROR` |
| B060 | `...-runner-s656h` | FAIL | 换节点重试，仍 `507035 aivec error` |
| **B050** | `...-runner-ldkkf` | FAIL（不同原因） | **没有 device error**；GSM8K 200 题跑完，得分 **0.0** |

**核心结论：**

1. **HCCL 端口冲突是真实问题，已通过 `HCCL_IF_BASE_PORT=16000` + 清理残留进程规避**；
2. **B060 的 `507057 / 507035` device error 不是端口问题、不是单节点问题**：3 台不同 B060 节点都复现；
3. **B050 不出现 device error**，说明该 device error 是 **B060 镜像特有**；
4. B050 虽然不崩，但 GSM8K 得分 0.0，属于另一个问题（输出/解析/模型兼容性），需要单独排查原始输出；
5. 当前不建议把 MiMo 失败归因于模型权重文件缺失：`audio_tokenizer` 已成功补齐，server 能加载并完成 GSM8K（B050）。

> **重要补充（2026-12-01 追加）：**
> 1. B060 与 B050 不是同一条代码线：B060 是 Ascend `release/20261215`，B050 是上游 `main`，两者文件差异较大（见 §10）；
> 2. 更关键的是，本用例实际启动参数是 `moe_a2a_backend='none'`、`enable_multimodal=None`、`mm_attention_backend=None`、`skip_server_warmup=False`，而开发启动脚本使用的是 `deepep` + `--enable-multimodal` + `--mm-attention-backend ascend_attn` + `--skip-server-warmup`；
> 3. 如果 SR 开发 PR 是 #53839（NPUGraph-safe native W8A8/BF16 MoE EP + DP-Attention），该 PR **既不在 B050、也不在 B060**（已按符号核查）；
> 4. 因此当前 MiMo 失败**不能直接定性为 B060 产品问题**，测试配置与开发脚本不一致是最大的混淆因素，建议先按开发脚本对齐再复跑（见 §10.5）。

---

## 2. 测试配置

### 2.1 启动参数

```text
sglang serve \
  --model-path /root/.cache/modelscope/hub/models/solinliu/MiMo-V2.5-W8A8 \
  --trust-remote-code \
  --mem-fraction-static 0.75 \
  --attention-backend ascend \
  --tp-size 8 \
  --reasoning-parser mimo \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --enable-multi-layer-eagle \
  --quantization modelslim \
  --speculative-draft-model-quantization unquant \
  --attn-dp-size 2 \
  --enable-dp-lm-head \
  --mm-enable-dp-encoder
```

### 2.2 测试环境

- 测试框架：`GSM8KAscendMixin`，200 题，5-shot，`eval_batch_size=128`
- 精度阈值：`accuracy >= 0.9`
- 启动超时：`timeout_for_server_launch = 2400`（B060 权重大、16 个 decode batch capture 慢，默认 10 分钟不够）
- 本轮新增：

```yaml
env:
  HCCL_IF_BASE_PORT: "16000"
```

- 启动前清理：

```bash
ps -eo pid,args | grep "[s]glang" | awk '{print $1}' | xargs -r kill -9
```

- 镜像：
  - B060：`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060`
  - B050：`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B050`

---

## 3. 时间线与结果

| # | 日期/时间 (UTC) | 镜像 | 节点 | 关键变化 | 结果 | 日志 |
|---|---|---|---|---|---|---|
| 1 | 11-30 11:43–11:57 | B060 | `6w2x8` | yml 下载 audio_tokenizer；超时调到 2400 | HCCL 端口冲突 + `507035` | https://github.com/Ascend/sglang/actions/runs/46410428172/job/141819688629 |
| 2 | 11-30 12:33–12:48 | B060 | `r7svg` | 加 `HCCL_IF_BASE_PORT=16000` + 清理进程 | 端口错误消失；`507057` | https://github.com/Ascend/sglang/actions/runs/46419740541/job/141851588965 |
| 3 | 12-01 01:11–01:26 | B060 | `s656h` | 换节点重试 | `507035` | https://github.com/Ascend/sglang/actions/runs/46551306317/job/142315145135 |
| 4 | 12-01 01:52–02:02 | **B050** | `ldkkf` | 切 B050 镜像 | 无 device error；GSM8K **0.0** | https://github.com/Ascend/sglang/actions/runs/46556715102/job/142333579846 |

> 表中 #1–#3 的 prefill graph 相关 job 均被临时跳过，只跑 MiMo；#4 同样只跑 MiMo。

---

## 4. 关键日志

### 4.1 HCCL 端口冲突（B060，#1）

```text
[PID: 2833] Communication_Error_Bind_IP_Port(EI0019):
Failed to enable listening for the host network adapter socket.
Reason: The IP address 10.0.1.77 and port 60000 have already been bound.
Solution: ... HCCL_IF_BASE_PORT ...
```

- 发生在 `507035` 之前（11:53:59）；
- 日志里同时出现客户端从 `127.0.0.1:60000` 发起请求，说明 HCCL 默认 base port 60000 与临时端口/其它进程冲突；
- 加 `HCCL_IF_BASE_PORT=16000` + 清理进程后，#2/#3/#4 都**不再出现**该错误。

### 4.2 B060 `507057`（#2，端口已修）

GSM8K 开始约 19 秒后：

```text
RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:24
NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(copy_stream),
error code is 507057
SUSPECT REMOTE ERROR
aivec error, error code = 0x800000
MTE accesses an invalid GM address or the cross-device memory access times out
```

调用栈：

```text
mimo_v2.py:1008  hidden_states = self.self_attn(...)
  -> ascend_backend.forward_extend
  -> run_sdpa_forward_extend
```

随后 server 被 `-9` 杀掉。

### 4.3 B060 `507035`（#1/#3，换节点仍复现）

```text
NPU function error: ... error code is 507035
AI CPU kernel execution failed ... kernelName=Sparse.../attention
aivec error
```

#3 在另一台节点 `s656h` 上，GSM8K 开始约 20 秒后同样报 `507035`，server `rc=-9`：

```text
[FIXTURE FAIL-FAST] server (pid=2751) exited rc=-9; aborting.
```

### 4.4 B050：不崩，但 GSM8K 0.0（#4）

- 没有 `Bind_IP_Port`；
- 没有 `507035 / 507057`；
- server 正常启动并完成 200 题：

```text
[METRIC] gsm8k_score=0.0 labels={"model": ".../MiMo-V2.5-W8A8", "eval": "gsm8k"}
{'score:std': np.float64(0.0), 'score': np.float64(0.0),
 'latency': 90.78, 'output_throughput': 1060.69}
```

- 生成了约 1060 token/s 的输出，说明 server 在正常解码，不是空跑；
- 但所有题目的最终答案都被判错或无法解析 → score 0.0。

---

## 5. 分析

### 5.1 端口问题已排除

`HCCL_IF_BASE_PORT=16000` + 清理残留进程后，B060 三台节点都不再报 `EI0019`。
因此后续的 `507057 / 507035` **不是端口冲突导致的**。

### 5.2 B060 device error 是镜像特有，不是节点/权重问题

- 3 台不同 B060 节点（`6w2x8`、`r7svg`、`s656h`）都在 GSM8K 开始后约 20 秒报同类 device error；
- 同一份权重、同一套测试代码、同一个 `HCCL_IF_BASE_PORT`；
- B050 节点 `ldkkf` 不报 device error；
- 因此更像是 **B060 镜像中 MiMo attention / SDPA / 多模态路径的运行时问题**，而不是单卡硬件或权重文件。

### 5.3 B050 的 0.0 是另一个问题

B050 能跑完 200 题，但 score=0.0。可能原因：

1. B050 的 MiMo 模型实现/算子与 B060 不同，输出格式或 chat template 不一致；
2. `--reasoning-parser mimo` 在 B050 上未生效或解析规则不同，导致答案提取失败；
3. B050 上 W8A8 量化路径输出异常（但 server 未报错）；
4. 评测脚本按 `####`/`ANSWER:` 提取答案，B050 的输出格式不匹配。

**需要看 B050 的原始 response 才能最终判断**；当前日志只有 score，没有保存单题输出。

### 5.4 与开发 PR #53732 的关系

MiMo 失败与 prefill graph 无关：

- MiMo 用例没有开 `--cuda-graph-backend-prefill breakable`；
- 错误发生在 `mimo_v2.py` 的普通 prefill/extend attention 路径；
- 因此不要把这个 device error 归因于 prefill graph 的 PR #53732。

---

## 6. 请求开发协助

1. **B060 的 MiMo attention device error**
   - 复现：3 台 B060 节点，GSM8K 开始约 20 秒，`507057` / `507035`；
   - 栈：`mimo_v2.py:1008 -> ascend_backend.forward_extend -> run_sdpa_forward_extend`；
   - 请确认 B060 上 MiMo 的 `forward_extend` / SDPA kernel 是否有已知问题。

2. **B060 与 B050 的 MiMo 代码差异**
   - 为什么 B050 不崩、B060 崩？
   - 是否是 B060 上 MiMo attention kernel / 多模态 feature transport 的回归？

3. **B050 的 0.0 精度**
   - 请确认 B050 是否支持 `--reasoning-parser mimo` + `--mm-enable-dp-encoder` + `--attn-dp-size 2`；
   - 如需，我们可以补一条“单 prompt 原始 completion”日志，确认输出是否可读。

4. **推荐配置**
   - MiMo-V2.5-W8A8 目前在 A3-8 上推荐的镜像、CANN 版本、`attn-dp-size`、是否必须 `mm-enable-dp-encoder`；
   - 如果 B060 暂不支持 MiMo，请明确，我们把 MiMo 从本轮 CI 验证中移除。

---

## 7. 链接汇总

### 7.1 PR / 用例

- 验证 PR2：https://github.com/Ascend/sglang/pull/1483
- MiMo 用例：
  https://github.com/Ascend/sglang/blob/testcases-261015/test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py
- 开发 prefill graph PR #53732（与本问题无关）：
  https://github.com/sgl-project/sglang/pull/53732

### 7.2 Run / Job

- B060 #1（端口冲突 + 507035）：
  https://github.com/Ascend/sglang/actions/runs/46410428172/job/141819688629
- B060 #2（端口已修 + 507057）：
  https://github.com/Ascend/sglang/actions/runs/46419740541/job/141851588965
- B060 #3（换节点 + 507035）：
  https://github.com/Ascend/sglang/actions/runs/46551306317/job/142315145135
- B050 #4（无 device error + GSM8K 0.0）：
  https://github.com/Ascend/sglang/actions/runs/46556715102/job/142333579846

### 7.3 镜像

- B060：`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060`
- B050：`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B050`

### 7.4 关键代码

- `mimo_v2.py`：
  https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/mimo_v2.py
- `ascend_backend.py`：
  https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py
- `mimo_vl.py`：
  https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/mimo_vl.py

---

## 8. 复现方式

在 PR2 分支 `ci/sr1-sr3-validation` 上，只跑 MiMo job：

1. `.github/workflows/full-test-npu.yml` 中其他 job 加 `if: ${{ false }}`；
2. MiMo job 设置：

```yaml
env:
  HCCL_IF_BASE_PORT: "16000"
```

3. 启动前清理：

```bash
ps -eo pid,args | grep "[s]glang" | awk '{print $1}' | xargs -r kill -9
```

4. 镜像切到 B060 或 B050；
5. 运行：

```bash
python -u test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py
```

---

## 9. 当前状态

| 项 | 状态 |
|---|---|
| HCCL 端口冲突 | ✅ 已通过 `HCCL_IF_BASE_PORT=16000` + 清理进程解决 |
| B060 MiMo device error | ❌ 3 台节点复现，待开发分析 |
| B050 MiMo device error | ✅ 未复现 |
| B050 GSM8K 精度 | ❌ 0.0，待确认原始输出/解析 |
| MiMo 权重完整性 | ✅ `audio_tokenizer` 已补齐，server 可加载 |
| 与 prefill graph PR #53732 的关系 | 无关（MiMo 未开 prefill graph） |

**建议下一步：**

1. 开发先看 B060 的 `507057 / 507035`，重点 `mimo_v2.py` → `ascend_backend.forward_extend`；
2. 在 B050 上补一条单 prompt 原始 completion，确认 0.0 是解析问题还是模型输出问题；
3. 确认 MiMo 在 B060 是否支持；如果不支持，本轮 CI 不再继续跑 MiMo。

---

## 10. 补充：B050 / B060 镜像来源与 SR PR 核查（2026-12-01）

> 这一节是收到镜像元数据后补做的代码线核查。**结论：B050 与 B060 不是同一条代码线，B050 不能作为“只换镜像”的干净对照。**

### 10.1 两个镜像的来源

| 项 | B060 | B050 |
|---|---|---|
| 镜像 tag | `cann9.2.0-a3-B060` | `cann9.2.0-950-B050`（你提供的元数据） |
| 构建时间 | 2026-11-28 10:23 | 2026-11-20 16:51 |
| commit | `6c552cc0f1d1d8961f8d2fcc761d5844dda9913d` | `f6726b4caa0ea8215aa12acae3f00847cad4f97a` |
| branch | `release/20261215` | `main` |
| remote | `https://github.com/Ascend/sglang` | `https://github.com/sgl-project/sglang` |
| commit date | 2026-11-27 20:34 | 2026-11-20 16:23 |

注意：

- 你贴的是 `950-B050`（A5）的元数据；我们实际跑 MiMo 的是 `a3-B050`。
  如果 `a3-B050` 的 commit 不是 `f6726b4c`，下面的差异需要按实际 tag 重新核对；
- B060 是 Ascend release 分支，B050 是上游 main；两者不是简单的“同一份代码换镜像”。

### 10.2 关键文件差异

以你提供的两个 commit 对比：

| 文件 | B050 | B060 | 差异 |
|---|---|---|---|
| `ascend_ops.py` | 24221 B | 29599 B | B060 **+140 / −7**，包含 `_MegaMoEState`、`_init_fused_op`、`max_prefill_buffer_tokens`、DP row-size 等 |
| `mimo_v2.py` | 72139 B | 71565 B | B060 少 13 行（`get_input_embedding`、`block_k` 等） |
| `breakable_cuda_graph_backend.py` | 12487 B | 13140 B | B060 更新 |
| `prefill_cuda_graph_runner.py` | 117076 B | 121545 B | B060 更新 |
| `moe_runner/ascend.py` | 25563 B | 27115 B | B060 更新 |
| `breakable_npu_graph_backend.py` | 3926 B | 3926 B | 相同 |

说明：

- 基础 GraphBackend 重构在两个镜像里都有（`breakable_npu_graph_backend.py` 完全一致）；
- 但 B060 多了 release 分支上的后续改动，尤其是 `ascend_ops.py` 的 MegaMoE/fused_op 和 DP row-size 逻辑；
- `mimo_v2.py` 也有 13 行差异，说明 MiMo 代码本身也不是同一版本。

### 10.3 B050 是否包含 MiMo 用例对应的 SR 开发 PR

我们按两个最可能的 SR 相关 PR 做了核查：

#### 候选 1：#50691（MegaMoE fused_op，已合入）

- PR：https://github.com/sgl-project/sglang/pull/50691
- 合入时间：2026-11-26
- 核查结果：
  - B050 commit 是 2026-11-20，**早于 #50691 合入**；
  - B050 `ascend_ops.py` 没有 `_MegaMoEState` / `_init_fused_op`；
  - B060 `ascend_ops.py` 有这些符号。
- 结论：**B050 不包含 #50691，B060 包含。**

#### 候选 2：#53839（NPUGraph-safe W8A8/BF16 MoE EP + DP-Attention）

- PR：https://github.com/sgl-project/sglang/pull/53839
- 状态：open，未合入 main
- 核查结果：
  - 该 PR 引入的 `mask_dp_max_len_pad_rows`、`_resolve_layer_ep_placement` 在 B050 和 B060 中**都不存在**；
- 结论：**B050 不包含 #53839，B060 也不包含 #53839。**

#### 结论

- 如果你说的 SR 开发 PR 是 **#50691**：B050 不包含，B060 包含；
- 如果是 **#53839**：两个镜像都不包含；
- 如果是其它 PR：请给具体 PR 号，我们可以按 commit / 文件逐项比对。

### 10.4 对 MiMo 结论的影响

1. **B060 的 device error 不能直接归因于“B060 镜像/CANN”**
   - B060 相比 B050 多了 release 分支的代码改动（MegaMoE、DP row-size、MiMo 代码差异等）；
   - device error 可能来自这些代码改动，而不是镜像本身。

2. **B050 的 0.0 也不能当作“B050 通过”**
   - B050 是上游 main 的旧 commit，可能缺少 Ascend 的 MiMo 适配/修复；
   - 0.0 更像是 B050 代码与 MiMo 用例不兼容，而不是模型精度真实为 0。

3. **要得到干净的对照，建议二选一**
   - 用同一 Ascend release 分支（`6c552cc0`）构建两个镜像：一个包含 SR PR，一个 revert SR PR；
   - 或在 B060 上通过配置隔离 MegaMoE/fused_op（例如 `--moe-a2a-backend deepep` 或关闭 fused_op），对比 device error 是否消失；
   - 或者从 release 分支 11-20 到 11-27 之间做 commit bisect。

4. **请开发确认**
   - MiMo-V2.5-W8A8 在 A3-8 上推荐的官方镜像/commit 是哪一个？
   - SR 开发 PR 的具体 PR 号；
   - 如果 B060 的 release 分支改动（MegaMoE / DP row-size / MiMo 13 行差异）与 MiMo 不兼容，请给一个可用配置或回退方案。

### 10.5 测试配置与开发启动脚本的差异

从 server 启动日志的 `server_args` 提取到的实际值：

| 参数 | 本次 CI 用例 | 开发启动脚本 | 影响 |
|---|---|---|---|
| `moe_a2a_backend` | **`none`** | **`deepep`** | **最大差异**；`none` 走 StandardDispatcher / native EP 路径，正是 #53839 要修的场景 |
| `enable_multimodal` | `None` | `--enable-multimodal` | 多模态路径未显式打开 |
| `mm_attention_backend` | `None` | `--mm-attention-backend ascend_attn` | vision/audio attention 后端不同 |
| `skip_server_warmup` | `False` | `--skip-server-warmup` | 启动阶段会多做 warmup |
| `max_running_requests` | 默认 | `64` | 并发不同 |
| `cuda_graph_bs_decode` | 默认 | `1 2 4 8 16 24 32` | decode graph 桶不同 |
| `disable_radix_cache` | `False` | `--disable-radix-cache` | 缓存行为不同 |
| `base_gpu_id` | 0 | 8 | 本地多实例场景不同 |
| `attn_dp_size` | 2 | 2（`--dp-size 2 --enable-dp-attention`） | 一致 |
| `mm_enable_dp_encoder` | True | True | 一致 |
| `quantization` / EAGLE 参数 | modelslim / EAGLE | modelslim / EAGLE | 一致 |

**结论：本次 CI 用例并没有按开发启动脚本的配置跑。**

- 开发脚本用 `deepep`；
- CI 用例实际用 `moe_a2a_backend='none'`；
- 如果 SR 开发 PR 是 #53839（NPUGraph-safe native W8A8/BF16 MoE EP + DP-Attention），它针对的正是 `none` 路径，而 **B050/B060 都不包含该 PR**；
- 因此 B060 的 device error 很可能是“未合入 SR PR + 使用了 PR 目标路径”导致的，而不是 B060 镜像本身的问题。

### 10.6 下一步优先级（修正）

1. **先对齐开发启动脚本，在 B060 上重跑 MiMo**：
   - `--moe-a2a-backend deepep`
   - `--enable-multimodal`
   - `--mm-attention-backend ascend_attn`
   - `--skip-server-warmup`
   - `--max-running-requests 64`
   - `--cuda-graph-bs-decode 1 2 4 8 16 24 32`
   - `--disable-radix-cache`
2. 如果对齐后 B060 仍报 `507057 / 507035`，再按 §10.4 做同分支镜像对照或 commit bisect；
3. B050 的 0.0 在配置对齐后再判断；如果仍为 0.0，再抓单题原始输出确认是解析问题还是模型输出问题；
4. 向开发确认 SR PR 的具体编号：
   - 如果是 #50691：B050 不包含，B060 包含；
   - 如果是 #53839：B050 和 B060 都不包含；
   - 如果是其它 PR：需要 PR 号做逐文件核查。

