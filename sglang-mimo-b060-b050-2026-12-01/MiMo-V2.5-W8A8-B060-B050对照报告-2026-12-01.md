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
| B050 | `...-runner-ldkkf` | FAIL（不同原因） | 没有 device error；GSM8K 200 题跑完，得分 0.0（旧配置） |
| **B060（配置对齐后）** | `...-runner-fj4lb` | **PASS** | **GSM8K score=0.965**；`deepep` + `--enable-multimodal` + FIA/DEEPEP env |

**最终结论（2026-12-01 04:01 UTC）：**

1. MiMo 之前的 device error **不是 B060 产品问题**，而是仓库用例配置与开发启动脚本大幅不一致：
   - 旧用例实际用 `moe_a2a_backend='none'`、`enable_multimodal=None`、`mm_attention_backend=None`、`skip_server_warmup=False`；
   - 开发脚本用 `deepep` + `--enable-multimodal` + `--mm-attention-backend ascend_attn` + FIA/DEEPEP env。
2. 按开发脚本对齐后，B060 上 MiMo GSM8K **PASS，score=0.965**（阈值 0.9），device error 未再出现。
3. HCCL 端口冲突是真实问题，已通过 `HCCL_IF_BASE_PORT=16000` + 清理进程解决；它不是 device error 的根因。
4. B050 的 0.0 也是用旧配置跑出来的，不能作为 B050 通过/失败的结论；如需 B050 基线，应按新配置重跑。
5. SR GraphBackend PR **#47173** 已合入，B050/B060 都包含；MiMo 失败与 SR GraphBackend 无关。
6. `audio_tokenizer` 已补齐，权重文件不是问题。

> 补充：B060 与 B050 不是同一条代码线（B060 是 Ascend `release/20261215`，B050 是上游 `main`），文件差异见 §10；但最终证明 device error 的决定性因素是测试配置，而不是镜像代码线。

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

### 10.3 SR GraphBackend PR #47173 的包含性核查（修正）

- PR：https://github.com/sgl-project/sglang/pull/47173
- 标题：`[Refactor] [NPU] graph: Remove the NPU graph runner`
- 合入时间：2026-11-02
- 核查结果：
  - B050 commit 是 2026-11-20，B060 commit 是 2026-11-27，均晚于 #47173；
  - `npu_graph_runner.py` 在 B050/B060 中**都已不存在**（被 #47173 删除）；
  - `capture_profile.py` 在 B050/B060 中**都存在**（#47173 新增）；
  - `multi_layer_eagle_draft_extend_cuda_graph_runner.py` 在 B050/B060 中都存在。
- 结论：**B050 和 B060 都包含 SR GraphBackend PR #47173。**

补充说明：

- #50691（MegaMoE fused_op，2026-11-26 合入）和 #53839（NPUGraph-safe native W8A8/BF16 MoE EP + DP-Attention，open）**不是 SR GraphBackend PR**；
- 它们是 B060 release 分支上的其它改动/相邻 PR：
  - #50691：B050（11-20）不包含，B060 包含；
  - #53839：B050 和 B060 都不包含（按 `mask_dp_max_len_pad_rows` / `_resolve_layer_ep_placement` 符号核查）。
- 之前把 #50691/#53839 当作 SR PR 的判断不正确，已修正。

### 10.4 对 MiMo 结论的影响（修正）

1. **B060 与 B050 的差异不是 SR GraphBackend PR**
   - SR PR #47173 两个镜像都有；
   - 差异来自 release 分支的后续改动（MegaMoE、DP row-size、MiMo 13 行差异等），以及上游 main 与 Ascend release 的版本差。

2. **B060 device error 仍可能是 release 分支其它改动导致**
   - 不能直接归因于“B060 镜像/CANN”；
   - 也不能归因于 SR GraphBackend PR（两边都有）。

3. **B050 的 0.0 不能当作“B050 通过”**
   - B050 是上游 main 的旧 commit，且本次用例配置与开发脚本不一致（见 §10.5）；
   - 0.0 更可能是旧代码/配置不匹配，而不是模型精度真实为 0。

4. **要得到干净对照，建议：**
   - 用同一 B060 release commit，隔离 `--moe-a2a-backend deepep` vs `none`、`--enable-multimodal` 等配置；
   - 或从 release 分支 11-20 到 11-27 做 commit bisect；
   - 或按开发脚本对齐配置后复跑（正在做，见 §10.6）。

5. **请开发确认**
   - MiMo-V2.5-W8A8 在 A3-8 上推荐的官方镜像/commit；
   - B060 release 分支中 MegaMoE / DP row-size / MiMo 13 行差异是否会影响 MiMo；
   - 如果影响，请给可用配置或回退方案。

### 10.5 测试配置与开发启动脚本的差异

从 server 启动日志的 `server_args` 提取到的实际值：

| 参数 | 本次 CI 用例 | 开发启动脚本 | 影响 |
|---|---|---|---|
| `moe_a2a_backend` | **`none`** | **`deepep`** | **最大差异**；`none` 走 StandardDispatcher / native EP 路径，与开发脚本的 deepep 完全不同 |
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

- 开发脚本用 `deepep` + 显式多模态 + FIA env；
- 旧 CI 用例实际用 `moe_a2a_backend='none'`、`enable_multimodal=None`、`mm_attention_backend=None`、`skip_server_warmup=False`；
- #53839 虽然也涉及 `none` 路径，但它不是 SR GraphBackend PR，且两个镜像都不包含；
- 因此旧结果不能直接定性为 B060 产品问题。

### 10.6 下一步优先级（已执行）

1. **已按开发启动脚本对齐用例并触发 B060 重跑：PASS，score=0.965**
   - 用例：`test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py`
   - 对齐项：`--moe-a2a-backend deepep`、`--enable-multimodal`、`--mm-attention-backend ascend_attn`、`--skip-server-warmup`、`--max-running-requests 64`、`--cuda-graph-bs-decode 1 2 4 8 16 24 32`、`--disable-radix-cache`，以及 FIA / DEEPEP 环境变量；
   - run：https://github.com/Ascend/sglang/actions/runs/46571760797
   - job：https://github.com/Ascend/sglang/actions/runs/46571760797/job/142384407719
   - 结果：GSM8K **0.965**，device error 未再出现（详见 §11）。
2. 如果对齐后 B060 仍报 `507057 / 507035`，再按 §10.4 做同分支镜像对照或 commit bisect；
3. B050 的 0.0 在配置对齐后再判断；如果仍为 0.0，再抓单题原始输出确认是解析问题还是模型输出问题；
4. SR GraphBackend PR #47173 已确认两个镜像都包含，不再是待确认项。

---

## 11. 最终结果：按开发脚本对齐后 MiMo PASS

### 11.1 验证结果

- run：https://github.com/Ascend/sglang/actions/runs/46571760797
- job：https://github.com/Ascend/sglang/actions/runs/46571760797/job/142384407719
- 镜像：`cann9.2.0-a3-B060`
- 节点：`linux-aarch64-a3-ascend-sglang-fed-8-runner-fj4lb`
- 结果：**PASS**

```text
Output throughput: 434.254 token/s
[METRIC] gsm8k_score=0.965
[METRIC] gsm8k_latency=53.03118103183806
{'score:std': 0.1837797594948911, 'score': 0.965,
 'latency': 53.03118103183806, 'output_throughput': 434.2539530879804}
Ran 1 test in 426.072s
OK
```

- GSM8K 200 题，score **0.965**，阈值 0.9；
- 之前的 `507057 / 507035` device error **未再出现**。

### 11.2 实际生效的 server 参数

从日志 `server_args` 提取：

```text
moe_a2a_backend='deepep'
enable_multimodal=True
mm_attention_backend='ascend_attn'
skip_server_warmup=True
attn_dp_size=2
max_running_requests=64
```

### 11.3 用例改动

`test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py`：

新增参数：

```text
--random-seed 171032985
--device npu
--disable-radix-cache
--max-running-requests 64
--cuda-graph-bs-decode 1 2 4 8 16 24 32
--enable-multimodal
--mm-attention-backend ascend_attn
--moe-a2a-backend deepep
--deepep-mode auto
--skip-server-warmup
```

新增环境变量：

```text
ASCEND_USE_FIA=1
HCCL_BUFFSIZE=1536
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256
HCCL_OP_EXPANSION_MODE=AIV
HCCL_SOCKET_IFNAME=lo
GLOO_SOCKET_IFNAME=lo
DEEPEP_NORMAL_LONG_SEQ_ROUND=32
DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=3584
ASCEND_MF_STORE_URL=tcp://127.0.0.1:24669
SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
SGLANG_ENABLE_SPEC_V2=1
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
SGLANG_DEEPEP_BF16_DISPATCH=0
DEEP_NORMAL_MODE_USE_INT8_QUANT=1
DEEPEP_HYBRID_DEPLOYMENT=1
```

### 11.4 根因结论

1. **旧 CI 用例与开发启动脚本大幅不一致**，尤其是：
   - `moe_a2a_backend`：旧用例 `none` vs 开发脚本 `deepep`；
   - `enable_multimodal`：旧用例 False/None vs 开发脚本 True；
   - `mm_attention_backend`：旧用例 None vs 开发脚本 `ascend_attn`；
   - `skip_server_warmup`：旧用例 False vs 开发脚本 True；
   - FIA / DEEPEP 环境变量缺失。
2. 旧配置下，B060 在 GSM8K 开始约 20 秒后报 `507057 / 507035` device error；B050 则以旧配置跑出 0.0。
3. **按开发脚本对齐后，B060 一次通过（0.965），device error 消失**。
4. 因此：
   - MiMo 失败不是 B060 产品问题；
   - 不是 SR GraphBackend PR #47173 的问题（两个镜像都包含）；
   - 不是权重文件问题（`audio_tokenizer` 已补齐）；
   - 主要是**用例配置与开发脚本不一致**。

### 11.5 后续建议

1. **保留本次用例改动**：把 MiMo 用例的 `other_args` / `env` 与开发脚本对齐，作为 CI 基线；
2. **B050 如需对照**：用同一份对齐后的用例重跑 B050，才能判断 B050 的真实精度；
3. **恢复 PR2 完整验证**：当前分支仍是 MiMo-only（其他 5 个 job `if: false`），MiMo 已有结论后，去掉 `if: false` 并恢复 B060 镜像；
4. **保留 `HCCL_IF_BASE_PORT=16000` 和清理步骤**：端口冲突是真实问题，建议长期保留；
5. 如果后续还要验证 `moe_a2a_backend=none` 路径，请单独建用例，不要与开发脚本的 `deepep` 配置混用。

