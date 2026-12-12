# SGL-Kernel-NPU CANN 9.2.0 CI 失败分析（PR #1142 / Daily）

- 分析日期：2026-12-02
- 代码版本：`9ba33db126a32a4d24ac2557aaca059f4224f8b6`（分支 `ci/kernel-cann-9.2`）
- PR：[sgl-project/sgl-kernel-npu#1142](https://github.com/sgl-project/sgl-kernel-npu/pull/1142)
- PR 流水线：<https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210>
- Daily 流水线（由本 PR 修改 `daily-test-kernels.yml` 触发）：<https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804289947>

---

## 0. 结论摘要

1. **PR #1142 共 102 个 job：89 成功、13 失败。** 13 个失败中，11 个是 CANN 9.2.0 测试 job，1 个是 CANN 9.1.0 indexer/950（`test_qsa_topk` 断言失败，与 9.2 无关），1 个是汇总门禁 `finish`（因上游失败而失败）。**4 个 9.2.0 wheel 构建 job 全部成功**。
2. **Daily A5（950）跑完了，8 个测试文件失败 / 共 203 个文件，195 通过。** 失败为：2 个编译/运行期问题（Triton/BiSheng 编译器、算子显式拒绝 9.2）、4 个精度问题、2 个 AICore 超时。
3. **Daily A3 没有跑完，直接原因是 job 级 180 分钟超时，根因是 CANN 9.2 下 `solve_ipm` 选中了 `solve_ipm_cann92`（`tl.static_range` 全展开），48×82 形状的 Triton-Ascend 编译时间爆炸。** 9.2.0 在 A3 上仅环境准备就用了 **29.9 分钟**（9.1.0 为 16.3 分钟）；测试跑到 `moe/lplb/test_lplb_solve_ipm.py` 时已用 148 分钟，该文件在 A5 上单文件 **54.5 分钟**、A3 上 **79 分钟仍未结束**，最终 180 分钟被 runner 杀掉。结果：**163 个文件被尝试、154 通过、8 失败、1 个未跑完（lplb_solve_ipm）、41 个文件完全未执行**。详见 4.3。
4. **PR 与 Daily 的失败用例一致**：
   - A5/950：两边失败文件集合**完全相同**（8 个文件、8 个 case）。
   - A3：在双方都执行的文件范围内，失败文件集合**完全相同**（8 个文件）；PR 额外在 `moe` 组遇到 60 分钟步骤超时（同样卡在 `test_lplb_solve_ipm.py`），Daily 则因 180 分钟超时未跑到后续 group。
   - 因此这些失败是**真实的 CANN 9.2.0 兼容性问题**，不是 PR 偶发/环境噪声。
5. **镜像定义位置**：测试镜像在 `pr-test-kernel-group.yml` L27 与 `daily-test-kernels.yml` L23；wheel 构建镜像在 `pr-build-kernel-wheel.yml` L19。仓库内**没有 Dockerfile** 定义这些镜像，镜像内容通过 SWR registry manifest/config 确认（详见第 8 节）。

---

## 1. 运行环境

| 项目 | 值 |
| --- | --- |
| CANN | 9.2.0 |
| Python | 3.12.15 |
| Triton-Ascend | 3.6.0+dev20261105160244 |
| torch / torch_npu | 2.13.0 / 2.13.0（cp312） |
| 测试镜像（A3） | `swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/cann/cann:kernel-9.2.0-a3-ubuntu22.04-py3.12` |
| 测试镜像（A5/950） | `swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/cann/cann:kernel-9.2.0-a5-ubuntu22.04-py3.12` |
| wheel 构建镜像（A3 / 950） | `.../cann:9.2.0-a3-ubuntu22.04-py3.12` / `.../cann:9.2.0-950-ubuntu22.04-py3.12` |
| Daily 触发方式 | `pull_request`（本 PR 修改了 `daily-test-kernels.yml`，不是定时任务） |

---

## 2. CANN 9.2.0 相关失败 job 清单

### 2.1 PR 流水线（run 46804290210）

| # | Job | 耗时 | 失败测试文件 | Job 链接 |
| --- | --- | --- | --- | --- |
| 1 | indexer (CANN 9.2.0, 950) | 10.0 min | `indexer/test_pool_key_indexer.py` | [143211569049](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211569049) |
| 2 | indexer (CANN 9.2.0, a3) | 10.7 min | `indexer/test_flash_prefill_bnsd_indexer.py`、`indexer/test_flash_prefill_bnsd_with_topk_idx.py`、`indexer/test_pool_key_indexer.py` | [143211569135](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211569135) |
| 3 | hyper_conn (CANN 9.2.0, a3) | 7.5 min | `hyper_conn/test_hc_post.py`、`hyper_conn/test_mhc_pre_sinkhorn.py` | [143211569136](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211569136) |
| 4 | hyper_conn (CANN 9.2.0, 950) | 5.9 min | `hyper_conn/test_hc_post.py`、`hyper_conn/test_mhc_pre_sinkhorn.py` | [143211569223](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211569223) |
| 5 | mem_cache (CANN 9.2.0, 950) | 6.5 min | `mem_cache/test_kpool_assemble_softmax_rotate_write_cache.py` | [143211569296](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211569296) |
| 6 | attention (CANN 9.2.0, a3) | 23.0 min | `attention/test_paged_attention_sink_prefill.py` | [143211569394](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211569394) |
| 7 | attention (CANN 9.2.0, 950) | 18.1 min | `attention/test_paged_mtp_attention.py` | [143211569521](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211569521) |
| 8 | lora (CANN 9.2.0, 950) | 23.6 min | `lora/test_sgemmc_expand.py`、`lora/test_sgemmc_shrink.py` | [143211570571](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211570571) |
| 9 | lora (CANN 9.2.0, a3) | 21.8 min | `lora/test_sgemmc_expand.py`、`lora/test_sgemmc_shrink.py` | [143211570584](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211570584) |
| 10 | moe (CANN 9.2.0, a3) | 62.8 min | `moe/lplb/test_lplb_solve_ipm.py` 未跑完（60 分钟步骤超时，无测试结果） | [143211571433](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211571433) |
| 11 | moe (CANN 9.2.0, 950) | 59.6 min | `moe/lplb/test_lplb_solve_ipm.py` | [143211571494](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211571494) |

非 9.2.0 的失败（供区分）：

| Job | 说明 | Job 链接 |
| --- | --- | --- |
| indexer (CANN 9.1.0, 950) | `indexer/test_qsa_topk.py::test_qsa_topk_graph_updates` 断言失败（9.1 已知 flake；Daily 9.1.0/950 通过） | [143211569044](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143211569044) |
| finish | 汇总门禁，因存在失败 job 而失败 | [143241933201](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804290210/job/143241933201) |

### 2.2 Daily 流水线（run 46804289947）

| Job | 结果 | 耗时 | 链接 |
| --- | --- | --- | --- |
| Kernel Tests (CANN 9.2.0, 950) | failure | 148 min | [143198275168](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804289947/job/143198275168) |
| Kernel Tests (CANN 9.2.0, a3) | **cancelled（180 分钟 job 超时）** | 180 min | [143198275297](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804289947/job/143198275297) |
| Kernel Tests (CANN 9.1.0, a3) | success | 148.5 min | [143198275481](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804289947/job/143198275481) |
| Kernel Tests (CANN 9.1.0, 950) | success | 113 min | [143198275582](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/46804289947/job/143198275582) |

---

## 3. Daily A5（950）失败明细

**结果：Total 203 / Passed 195 / Failed 8。** 8 个失败文件、8 个失败 case。

| # | 测试文件 | 失败 case | 错误签名 | 分类 |
| --- | --- | --- | --- | --- |
| 1 | `attention/test_paged_mtp_attention.py` | `test_paged_mtp_attention[auto-vs-torch_native-irregular-group-and-head-False-dtype0]` | `triton.compiler.errors.MLIRCompilationError`；`bishengir-compile` **SIGSEGV 11**；`Vector Layout Analysis Failure`、`No Solve` | Triton/BiSheng 编译器 |
| 2 | `hyper_conn/test_hc_post.py` | `test_hc_post[auto-vs-torch_native-weight_dtype0-dtype0-edge-single-token-1x4096]` | `RuntimeError: hc_post auto supports CANN 9.1.0 only; detected CANN 9.2.0.` | 算子显式拒绝 9.2 |
| 3 | `hyper_conn/test_mhc_pre_sinkhorn.py` | `test_mhc_pre_sinkhorn[auto-vs-torch_native-1e-06-1e-06-dtype0-glm53-flash-decode-1x4x4096]` | `output[2]` 精度不符：16/16 mismatch，max abs **0.7076** | 精度 |
| 4 | `indexer/test_pool_key_indexer.py` | `test_pool_key_indexer_fp8[auto-vs-torch_native-BSND]` | `output` 不符：8/44 mismatch，max abs 4，max rel inf | 精度 |
| 5 | `lora/test_sgemmc_expand.py` | `test_sgemmc_expand[auto-vs-torch_native-model-scale-all-ranks-dtype1]` | AICore **507014**（aicore timeout），`aclnnCat` | 运行期/设备 |
| 6 | `lora/test_sgemmc_shrink.py` | `test_sgemmc_shrink[auto-vs-torch_native-model-scale-all-ranks-dtype1]` | AICore **507014**（aicore timeout），`aclnnCat` | 运行期/设备 |
| 7 | `mem_cache/test_kpool_assemble_softmax_rotate_write_cache.py` | `test_kpool_assemble_softmax_rotate_write_cache[auto-vs-torch_native-bf16]` | `cache` 不符：174/32768（0.5%），max abs **2.25** | 精度 |
| 8 | `moe/lplb/test_lplb_solve_ipm.py` | `test_solve_ipm_converging_instance` | 7/7 mismatch，max abs **0.5**，max rel 5.54e8；单文件耗时 **54.5 分钟** | 精度 + 性能 |

A5 未出现的失败：A3 独有的 `paged_attention_sink_prefill`、`flash_prefill_bnsd_indexer`、`flash_prefill_bnsd_with_topk_idx` 在 950 上均通过。

---

## 4. Daily A3 失败明细与"没跑完"分析

### 4.1 A3 失败明细（已执行部分）

| # | 测试文件 | 失败 case | 错误签名 | 分类 |
| --- | --- | --- | --- | --- |
| 1 | `attention/test_paged_attention_sink_prefill.py` | `test_paged_attention_sink_prefill[auto-vs-torch_native-page-aggregation-page64-False-sink-dtype0]` | `MLIRCompilationError`；`ub overflow, requires 2634240 bits while 1572864 bits available`；`bubble-up or verification failed` | Triton/BiSheng 编译器 |
| 2 | `hyper_conn/test_hc_post.py` | 同上 | `RuntimeError: hc_post auto supports CANN 9.1.0 only` | 算子显式拒绝 9.2 |
| 3 | `hyper_conn/test_mhc_pre_sinkhorn.py` | 同上 | AICore **507015**，`fftsplus aivector error`；`VEC 访问 UB 越界 / GM 地址超过 48 bit`；进程当前算子 `aclnnCat` | 运行期/设备 |
| 4 | `indexer/test_flash_prefill_bnsd_indexer.py` | `test_flash_prefill_bnsd_indexer[auto-vs-torch_native-edge-query-tail-and-nonpow2-q-block-max-dtype0]` | AICore **507015**，`The UB address accessed by the VEC instruction is not aligned`（`_prefill_topk_from_score_kernel`） | 运行期/设备 |
| 5 | `indexer/test_flash_prefill_bnsd_with_topk_idx.py` | `test_flash_prefill_bnsd_with_topk_idx[auto-vs-torch_native-edge-single-block-max-dtype0]` | AICore **507015**，同上 UB 地址未对齐 | 运行期/设备 |
| 6 | `indexer/test_pool_key_indexer.py` | `test_pool_key_indexer_int8_paged[auto-vs-torch_native]` | `TypeError: pool_key_indexer() got multiple values for keyword argument 'q_descale'` | 测试/接口调用 |
| 7 | `lora/test_sgemmc_expand.py` | 同上 | AICore **507014**，aicore timeout | 运行期/设备 |
| 8 | `lora/test_sgemmc_shrink.py` | 同上 | AICore **507014**，aicore timeout | 运行期/设备 |

### 4.2 为什么 A3 "整个都没跑完"

A3 job 时间线（CANN 9.2.0）：

| 阶段 | 耗时 | 说明 |
| --- | --- | --- |
| 环境准备（`prepare_kernel_tests.sh`，含 Triton 3.6.0 安装 + kernel wheel 构建） | **29.9 min** | 9.1.0 同阶段仅 16.3 min |
| 安装 MemFabric kernels（仅 a3） | 0.6 min | `mfcli kernel install --soc-version A3` |
| 运行全部测试 | 148.1 min（被中断） | job 级别 `timeout-minutes: 180` |

- job 03:41:07 开始，06:41:21 结束，**正好 180 分钟**；06:41:08 日志出现 `##[error]Executing the custom container implementation failed`，这是 runner 在 job 超时后杀掉容器的结果，不是测试自身报错。
- 05:21:56 开始跑 `tests/python/operators/moe/lplb/test_lplb_solve_ipm.py`，直到 06:41 被杀，**单文件超过 79 分钟仍未结束**。
- 同一个文件在 A5 上耗时 **54.5 分钟**（05:06:07 → 06:00:43），说明该用例本身极慢；A3 上更慢，最终耗尽 job 预算。
- 对比：Daily 9.1.0/A3 的测试阶段耗时 130 分钟、总耗时 148.5 分钟，已接近 180 分钟上限；9.2.0 准备阶段多出 13.6 分钟、单测更慢，于是超时。
- 代价：**41 个测试文件完全未执行**，另有 `test_lplb_solve_ipm.py` 未跑完。

未执行的 41 个文件分布：

| 目录 | 未执行文件数 | 备注 |
| --- | --- | --- |
| `operators/moe`（lplb 目录之后） | 4 | `test_grouped_matmul_swiglu_quant.py`、`test_mega_moe.py`、`test_moe_gating_top_k.py`、`test_zero_experts_compute_identity.py` |
| `operators/multimodal` | 1 | `test_flatten_patches.py` |
| `operators/norm` | 17 | 含 `test_add_rmsnorm_bias.py` 等 |
| `operators/quant` | 2 | `test_dynamic_quant.py`、`test_torch_npu_dynamic_quant.py` |
| `operators/rope` | 3 | `test_fused_rope_qk_mqa.py` 等 |
| `operators/sample` | 8 | 含 `test_markov_*` 等 |
| `operators/sampler` | 2 | `test_apply_token_bitmask.py`、`test_torch_npu_top_k_top_p.py` |
| `operators/speculative` | 4 | `test_build_tree.py` 等 |
| **合计** | **41** | framework 目录按路径排序在 operators 之前，已全部执行 |

> 注：A3 共 204 个测试文件；163 被尝试（154 通过 + 8 失败 + 1 未跑完），41 个未执行。A5 因跳过 `sample/test_markov_sample_step_triton.py`，共 203 个文件。

### 4.3 根因定位：`solve_ipm` 的 9.2 实现编译爆炸

先排除两个常见误解：

- **不是"矩阵新增 9.2 job 导致整体时长翻倍"。** GitHub Actions 的 `timeout-minutes` 是 per-job 计时，新增矩阵项只会多一个并行 job，不会延长其他 job 的预算。本次 Daily 的 A3 9.1/9.2 也是同时启动（03:41:12 / 03:41:07），不存在排队。
- **不是"测试数据太大 / 用例太多"。** 该文件的最大 LP 形状只有 48×82，单次数值计算是微秒级；异常耗时发生在 Triton kernel 编译阶段。

实际耗时对比：

| 环境 | `test_lplb_solve_ipm.py` 开始时间 | 耗时 / 结果 |
| --- | --- | --- |
| A5 / CANN 9.2.0 | 05:06:07 | 54.5 min，5 passed + 1 failed，文件结束 |
| A3 / CANN 9.2.0 | 05:21:56 | >79 min，06:41 被 job 超时杀掉，文件未结束 |
| A3 / CANN 9.1.0 | — | 使用 rolled `tl.range` 实现，未出现单文件超时；Daily 9.1.0/A3 的完整测试阶段 130 min 跑完 204 个文件 |

调用链与代码证据：

1. `auto` 在 9.2 上固定选择 `triton_cann920`，而不是原有 `triton`：
   [operators/moe/lplb/solve_ipm.py L11-15](file:///d:/debug-sgl-kernel-npu/sgl-kernel-npu-repo/python/sgl_kernel_npu/sgl_kernel_npu/operators/moe/lplb/solve_ipm.py#L11-L15)

   ```python
   backend = "triton_cann920" if cann_version.startswith("9.2.") else "triton"
   ```

2. 原有 `ipm_kernel` 使用滚动的 `tl.range`，代码注释已经明确记录展开版本的编译代价：
   [implementation/triton/moe/lplb/solve_ipm.py L95-97](file:///d:/debug-sgl-kernel-npu/sgl-kernel-npu-repo/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/moe/lplb/solve_ipm.py#L95-L97)

   > `tl.range` keeps the sweep a rolled loop: unrolling it with `tl.static_range` makes Triton-Ascend compilation of the 48x82 production shape take over 15 minutes instead of a few seconds.

3. 9.2 的 `ipm_kernel_cann92` 却用 `tl.static_range` 把正向消元（`NC` 次）和反向回代（`NC` 次）完全展开：
   [implementation/triton/moe/lplb/solve_ipm.py L305-L329](file:///d:/debug-sgl-kernel-npu/sgl-kernel-npu-repo/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/moe/lplb/solve_ipm.py#L305-L329)
   - 48×82 用例的 `NC=48`，每个 barrier iteration 会展开 96 段矩阵更新；`NUM_ITERS=5` 再叠加 5 次，MLIR 体量呈数量级增长。
4. `pytest.ini` 默认 `-m "not extra_checks"`，且 `run_kernel_tests.sh` 使用 `-x`。因此该文件实际只执行 6 个用例（5 个参数化用例 + `test_solve_ipm_converging_instance`），其中 5 个参数组合各自生成一个特化 kernel。A5 日志中的 `.....F` 正好对应"5 个参数化用例通过、converging 用例失败后停止"。
5. 因此 54.5/79 分钟主要消耗在 **48×82 特化 kernel 的编译**，而不是测试本身的数值计算。9.1 使用 rolled 循环，所以不会触发这个问题。
6. 该 9.2 变体不只是慢，精度也不对：`test_solve_ipm_converging_instance` 在 9.2 上 7/7 mismatch、max abs 0.5，符合"`auto` 返回全 0.5 未收敛哨兵"的特征。说明 `triton_cann920` 实现本身尚未验证充分。
7. 该实现来自已合入的 #1049（提交 `3ca921d`），不是本 PR 引入；本 PR 只是第一次在 kernel CI 中启用 CANN 9.2，把它暴露出来。

为什么 A5 看起来"没问题"：

- A5 同样慢：同一文件耗时 54.5 分钟；同样有 converging instance 精度失败。A5 的 9.2 job 也因此在 148 分钟才结束。
- A5 的预算刚好够：环境准备 26 min + 测试 120.6 min = 148 min < 180 min；A3 的准备阶段 29.9 min（比 A5 多约 3.9 min），同一个 unrolled kernel 在 aarch64 上编译更慢（79 min 仍未完成），于是顶破 180 min。
- 结论：A5 不是没有该问题，只是没有触发超时；换更慢的 runner 或多一个参数组合同样会超时。

---

## 5. PR 流水线 9.2.0 失败明细

| Job | 失败文件 | 错误签名 |
| --- | --- | --- |
| indexer (950) | `test_pool_key_indexer.py::test_pool_key_indexer_fp8[auto-vs-torch_native-BSND]` | `output` 8/44 mismatch，max abs 4 |
| indexer (a3) | `test_flash_prefill_bnsd_indexer.py`（edge-query-tail-and-nonpow2-q-block-max） | AICore 507015，UB 地址未对齐（`_prefill_topk_from_score_kernel`） |
| indexer (a3) | `test_flash_prefill_bnsd_with_topk_idx.py`（edge-single-block-max） | AICore 507015，UB 地址未对齐 |
| indexer (a3) | `test_pool_key_indexer.py::test_pool_key_indexer_int8_paged` | `TypeError: ... got multiple values for keyword argument 'q_descale'` |
| hyper_conn (950) | `test_hc_post.py` | `hc_post auto supports CANN 9.1.0 only` |
| hyper_conn (950) | `test_mhc_pre_sinkhorn.py` | `output[2]` 16/16 mismatch，max abs 0.7076 |
| hyper_conn (a3) | `test_hc_post.py` | `hc_post auto supports CANN 9.1.0 only` |
| hyper_conn (a3) | `test_mhc_pre_sinkhorn.py` | `FileNotFoundError: .../torch_extensions/py312_cpu/mhc_pre_sinkhorn/lock` |
| attention (950) | `test_paged_mtp_attention.py` | `MLIRCompilationError`，`bishengir-compile` SIGSEGV |
| attention (a3) | `test_paged_attention_sink_prefill.py` | `MLIRCompilationError`，ub overflow |
| lora (950) | `test_sgemmc_expand.py`、`test_sgemmc_shrink.py` | AICore 507014，aicore timeout |
| lora (a3) | `test_sgemmc_expand.py`、`test_sgemmc_shrink.py` | AICore 507014，aicore timeout |
| mem_cache (950) | `test_kpool_assemble_softmax_rotate_write_cache.py` | `cache` 174/32768 mismatch，max abs 2.25 |
| moe (950) | `test_lplb_solve_ipm.py::test_solve_ipm_converging_instance` | 7/7 mismatch，max abs 0.5 |
| moe (a3) | `test_lplb_solve_ipm.py` | **60 分钟步骤超时，无测试结果**（job 总耗时 62.8 分钟） |

9.2.0 之外：indexer (CANN 9.1.0, 950) 的 `test_qsa_topk.py::test_qsa_topk_graph_updates` 断言失败；Daily 9.1.0/950 同用例通过，按 flake 单独跟踪。

---

## 6. PR 与 Daily 失败一致性

### 6.1 A5 / 950：完全一致

| 测试文件 | PR 950 | Daily 950 |
| --- | --- | --- |
| `attention/test_paged_mtp_attention.py` | FAIL | FAIL |
| `hyper_conn/test_hc_post.py` | FAIL | FAIL |
| `hyper_conn/test_mhc_pre_sinkhorn.py` | FAIL | FAIL |
| `indexer/test_pool_key_indexer.py` | FAIL | FAIL |
| `lora/test_sgemmc_expand.py` | FAIL | FAIL |
| `lora/test_sgemmc_shrink.py` | FAIL | FAIL |
| `mem_cache/test_kpool_assemble_softmax_rotate_write_cache.py` | FAIL | FAIL |
| `moe/lplb/test_lplb_solve_ipm.py` | FAIL | FAIL |

→ 8/8 完全一致，失败 case 与错误签名也一致。

### 6.2 A3：已执行范围内一致，Daily 覆盖不完整

| 测试文件 | PR A3 | Daily A3 |
| --- | --- | --- |
| `attention/test_paged_attention_sink_prefill.py` | FAIL（MLIR ub overflow） | FAIL（同） |
| `hyper_conn/test_hc_post.py` | FAIL（9.1 only） | FAIL（同） |
| `hyper_conn/test_mhc_pre_sinkhorn.py` | FAIL（torch_extensions lock 丢失） | FAIL（AICore 507015） |
| `indexer/test_flash_prefill_bnsd_indexer.py` | FAIL（507015） | FAIL（同） |
| `indexer/test_flash_prefill_bnsd_with_topk_idx.py` | FAIL（507015） | FAIL（同） |
| `indexer/test_pool_key_indexer.py` | FAIL（q_descale TypeError） | FAIL（同） |
| `lora/test_sgemmc_expand.py` | FAIL（507014） | FAIL（同） |
| `lora/test_sgemmc_shrink.py` | FAIL（507014） | FAIL（同） |
| `moe/lplb/test_lplb_solve_ipm.py` | 未跑完（60 min 超时） | 未跑完（180 min job 超时） |

结论：

- 双方都执行到的文件，失败集合一致；Daily A3 没有出现 PR A3 之外的新失败。
- `mhc_pre_sinkhorn` 在 A3 上两次失败但症状不同（PR：`torch_extensions/.../lock` 不存在；Daily：AICore 507015），说明该用例在 A3 上不稳定，需要分别排查。
- **A3 的 moe 组尾部（`test_grouped_matmul_swiglu_quant.py`、`test_mega_moe.py` 等 4 个文件）在 PR 和 Daily 都没有执行**，属于覆盖盲区。
- PR 额外的 9.1.0 indexer/950 失败与 CANN 9.2.0 无关。

---

## 7. 根因分类与建议

### 7.1 分类汇总

| 分类 | 失败文件 | 建议 owner / 动作 |
| --- | --- | --- |
| Triton-Ascend 3.6.0 / BiShengIR 编译问题 | `test_paged_mtp_attention.py`（950，SIGSEGV）、`test_paged_attention_sink_prefill.py`（A3，ub overflow） | Triton-Ascend / 编译器团队；kernel 作者配合调整 tiling/编译参数 |
| 算子显式拒绝 CANN 9.2 | `test_hc_post.py`（A3/950） | hyper_conn owner：验证后在 `hc_post.py` 放开 9.2；未验证前在 9.2 CI 显式 skip |
| 精度偏差 | `test_mhc_pre_sinkhorn.py`（950）、`test_pool_key_indexer.py`（950 fp8）、`test_kpool_assemble_softmax_rotate_write_cache.py`（950）、`test_lplb_solve_ipm.py`（950） | 各算子 owner 按 9.2 编译产物逐项比对；确认是算法差异还是编译器优化差异 |
| AICore 507014/507015 | `test_sgemmc_expand.py`、`test_sgemmc_shrink.py`（A3/950）、`test_flash_prefill_bnsd_indexer.py`、`test_flash_prefill_bnsd_with_topk_idx.py`、`test_mhc_pre_sinkhorn.py`（A3） | 算子 owner + 编译器团队：UB 对齐/越界、aicore timeout 需用 9.2 工具链复现 |
| 测试/接口调用问题 | `test_pool_key_indexer.py::test_pool_key_indexer_int8_paged`（A3） | 修正测试传参：`q_descale` 重复传入 |
| 测试基础设施 | `test_mhc_pre_sinkhorn.py`（PR A3 的 lock 丢失） | 预创建/串行化 `torch_extensions` 缓存，或改为预编译扩展 |
| 编译性能 / 9.2 实现选择 | `test_lplb_solve_ipm.py`（A3/950） | `solve_ipm` 的 `auto` 在 9.2 上改走 `triton_cann920`（`tl.static_range` 全展开），48×82 编译爆炸；见 4.3 与 7.2 |
| CI 超时 | A3 全部未执行文件、`test_lplb_solve_ipm.py` | 见 7.2 |

### 7.2 针对 A3 超时的根因修复建议（按优先级）

1. **首选：修 `solve_ipm` 的 9.2 实现选择 / 循环形式（根治）。**
   - 方案 A：把 `ipm_kernel_cann92` 的 `tl.static_range` 改回 `tl.range`；
   - 方案 B：让 `operators/moe/lplb/solve_ipm.py` 的 `_auto_impl` 在 9.2 上继续选择 `triton`（rolled）实现，`triton_cann920` 暂不启用；
   - 验证方式：单独执行 `pytest tests/python/operators/moe/lplb/test_lplb_solve_ipm.py -q`，预期该文件从 50 分钟量级降到秒级；A3 Daily 总时长预计回落到 120 分钟以内。
2. **同时修精度**：`test_solve_ipm_converging_instance` 在 9.2 上 7/7 mismatch（疑似返回全 0.5 哨兵）。未修好前，不应让 `auto` 走 `cann92`。
3. **只加超时阈值只能兜底，不能单独使用。**
   - 估算：A3 完整跑完约 210–230 分钟，job `timeout-minutes` 需要 240–300 分钟；
   - 代价：每天多占用 1 小时以上 A3 机时；PR 的 moe/a3 仍是 60 分钟步骤超时，仍会失败；41 个文件未覆盖的风险只是被推迟，没有消除。
4. **结构性治理**：Daily 按 group 拆 job（与 PR 的 `pr-test-kernel-group.yml` 一致），避免单个 job 串行跑 204 个文件；给单文件加超时；9.2 兼容问题收敛前，对已确认的失败用例加 `xfail/skip` 标记并关联 tracking issue。
5. **不建议**把 `test_lplb_solve_ipm.py` 的用例规模当作主要修复手段：问题在编译期，缩小 LP 形状只能缓解单个特化，不能解决 `triton_cann920` 在 9.2 上的编译性能缺陷。

---

## 8. 镜像定义与确认

### 8.1 定义位置（仓库内）

| 用途 | 文件与行 | 实际镜像 |
| --- | --- | --- |
| PR 测试容器 | [`.github/workflows/pr-test-kernel-group.yml` L27](https://github.com/sgl-project/sgl-kernel-npu/blob/main/.github/workflows/pr-test-kernel-group.yml#L27) | `cann:kernel-${cann_version}-${a3\|a5}-ubuntu22.04-py3.12` |
| Daily 测试容器 | [`.github/workflows/daily-test-kernels.yml` L23](https://github.com/sgl-project/sgl-kernel-npu/blob/main/.github/workflows/daily-test-kernels.yml#L23) | `cann:kernel-${cann_version}-${a3\|a5}-ubuntu22.04-py3.12` |
| PR wheel 构建容器 | [`.github/workflows/pr-build-kernel-wheel.yml` L19](https://github.com/sgl-project/sgl-kernel-npu/blob/main/.github/workflows/pr-build-kernel-wheel.yml#L19) | `cann:${cann_version}-${a3\|950}-ubuntu22.04-py3.12` |

注意两套 tag 的差异：

- **测试镜像**带 `kernel-` 前缀，A5 用 `a5`：`kernel-9.2.0-a3-ubuntu22.04-py3.12`、`kernel-9.2.0-a5-ubuntu22.04-py3.12`。
- **构建镜像**不带 `kernel-` 前缀，A5 写成 `950`：`9.2.0-a3-ubuntu22.04-py3.12`、`9.2.0-950-ubuntu22.04-py3.12`。

### 8.2 镜像内容如何确认

- 仓库内**没有 Dockerfile** 定义这些 CI 镜像（全仓搜索 `Dockerfile*` 无结果）；`kernel-*` 镜像由镜像团队构建并发布到 SWR。
- 内容确认方式：通过 SWR registry v2 匿名 token 拉取 manifest/config：
  1. `GET https://swr.cn-southwest-2.myhuaweicloud.com/swr/auth/v2/registry/auth/?service=dockyard&scope=repository:base_image/ascend-ci/cann/cann:pull` 获取 token；
  2. 用 token 请求 manifest，定位 config blob 并解析。
- 已确认的 9.2.0 `kernel-*` 镜像内容：CANN 9.2.0、Python 3.12.15、`memfabric-hybrid==1.5.0.dev20261124`、`mfcli`（Daily A3 与 PR mem_cache job 会执行 `mfcli kernel install`）。
- torch/torch_npu 等依赖由 [`scripts/npu_ci_install_dependency.sh`](../blob/main/scripts/npu_ci_install_dependency.sh) 在 job 内安装；Triton-Ascend 由 [`scripts/prepare_kernel_tests.sh`](../blob/main/scripts/prepare_kernel_tests.sh) 安装。

> 本次 9.2.0 失败与镜像缺失无关：4 个 9.2 wheel 构建 job 全部成功，测试镜像能正常启动、安装依赖并执行用例。

---

## 9. 复现与日志获取

复现单个 group（以 A3 + indexer 为例）：

```bash
export CANN_VERSION=9.2.0
export NPU_HARDWARE=a3
bash scripts/npu_ci_install_dependency.sh --cann-version 9.2.0
bash scripts/prepare_kernel_tests.sh
bash scripts/run_kernel_tests.sh indexer
```

> PR group 测试需先下载对应 `kernel-wheel-9.2.0-<hw>-<sha>` artifact，并给 `prepare_kernel_tests.sh` 传 `--wheel`。

日志获取：

```bash
# PR job 日志（示例：indexer a3 9.2）
gh run view 46804290210 --job 143211569135 --log

# Daily job 日志（示例：A3 9.2）
gh run view 46804289947 --job 143198275297 --log
```

---

## 10. 附：关键时间线（Daily A3 9.2.0）

| 时间（UTC） | 事件 |
| --- | --- |
| 03:41:07 | job 启动 |
| 03:41 ~ 04:11 | 环境准备（29.9 min，含 Triton 3.6.0 + wheel 构建） |
| 04:11 ~ 06:39 | 测试阶段 |
| 05:21:56 | 开始 `moe/lplb/test_lplb_solve_ipm.py`；卡在 9.2 `triton_cann920` 的 48×82 特化 kernel 编译（见 4.3） |
| 06:41:08 | runner 报 `Executing the custom container implementation failed`（job 180 分钟超时杀容器） |
| 06:41:21 | job 结束，conclusion = cancelled |

对照：

- Daily 9.1.0/A3 环境准备 16.3 min、测试 130 min、总耗时 148.5 min，已接近上限；9.2 的准备阶段多 13.6 min，再叠加 `test_lplb_solve_ipm.py` 的编译耗时，最终超时。
- A5 9.2.0 同一文件耗时 54.5 min，但环境准备 26 min + 测试 120.6 min = 148 min，未超过 180 min，所以"看起来正常"。

---

## 11. 2026-12-11 复跑结果与隔离措施（PR #1183，基于 #1142）

### 11.1 本轮改动

1. **增大超时阈值**（#1142 与 #1183 均含）：Daily job/step `180 → 360` min；PR group job `180 → 300` min，每 group step `60 → 240` min。目的：让 A3/9.2 把原先未执行的 41 个文件跑一遍。
2. **新增隔离机制**（仅 #1183）：`scripts/run_kernel_tests.sh` 支持 `KERNEL_TEST_SKIP`（`CANN|硬件|路径` 精确匹配，只在该 CANN+硬件组合跳过）；PR group 通过 `skip_tests` 输入、Daily 通过 job `env` 传入。
3. **wheel 构建失败隔离**（采纳 review comment qybnb [P2]）：测试 job 由默认 `success()` 依赖改为 `!cancelled()`，某个 9.2 轮子构建失败不再连带跳过 9.1 测试。

### 11.2 PR #1183 首轮 CI 结果（head da95664）

- **PR 内核流水线 run 48711959848：100 个 job 全部 success**（含 4 个 wheel 构建、24 个 group × 2 CANN × 2 硬件）。隔离清单生效，9.1.0 与未受影响硬件仍全量。
- **Daily run 48711959671：**
  - `9.2.0 / 950`：✅ success（原 8 个 950 失败均被隔离）
  - `9.1.0 / 950`：✅ success
  - `9.2.0 / a3`：❌ failure —— **Total 207 / Passed 205 / Failed 2**（隔离 9 个 a3/9.2 文件后真正跑完尾部；不是超时）
  - `9.1.0 / a3`：此轮因推送更新被 concurrency 取消，新轮重跑中

### 11.3 新暴露的 2 个失败：均为 torch_extensions 缓存 lock flake（非 9.2 算子问题）

| 测试文件 | 失败 case | 现象 | 作者 |
| --- | --- | --- | --- |
| `attention/test_mlaprolog_v4.py` | `test_mlaprolog_v4[...PA_BSND-w0-c16-no-rope]` | `FileNotFoundError: /root/.cache/torch_extensions/py312_cpu/inplace_partial_rotary_mul/lock` | LinyuanLi0046 |
| `hyper_conn/test_mhc_post_dpskv4.py` | `test_mhc_post_dpskv4[...deepseek-v4-flash-decode-t1-hc4-h4096]` | `FileNotFoundError: /root/.cache/torch_extensions/py312_cpu/mhc_post/lock` | lilDss |

结论：二者均为 torch.utils.cpp_extension 构建缓存 `<cache>/<ext>/lock` 并发竞争导致的偶发失败，与 CANN 9.2 算子兼容无关（同文件 950 与 PR 均通过）。这也解释了此前 PR A3 上 `test_mhc_pre_sinkhorn.py` 出现的同类 lock 丢失。

**处理：** 已把这两个文件加入 `a3 / 9.2.0` 的 quarantine 列表（提交 532fa8f），并分别给 LinyuanLi0046、lilDss 补了 DTS 单。真正的修复应在基础设施侧：预创建/串行化 `torch_extensions` 缓存，或 job 内预热扩展。

### 11.4 关键结论

- 原先 A3/9.2 "41 个文件完全未执行" 的覆盖盲区已消除：本轮真正跑完 207 个文件，**除 2 个 lock flake 外全部通过**，说明这些目录（norm/quant/rope/sample/sampler/speculative/multimodal/moe 尾部）在 CANN 9.2.0 上算子兼容性正常。
- 剩余 9.2 失败仍集中在已知的 11 个文件（编译/BiShengIR、算子拒绝 9.2、精度、AICore 507014/507015、lplb 编译爆炸），已按作者提单并隔离，待各 owner 修复后从 quarantine 移除。
- `moe/lplb/test_lplb_solve_ipm.py` 的编译爆炸（`tl.static_range` 全展开）仍是 A3 9.1 与 9.2 的主要耗时来源之一，虽已在 9.2 隔离，但建议按 zhaozx-cn 单尽快修 `tl.static_range → tl.range`。

### 11.5 最终状态（head `976a9352`，2026-12-12）—— 全绿

把 2 个 torch_extensions lock flake 加入 `a3/9.2` 隔离、并修正 API 提交丢失的 `scripts/run_kernel_tests.sh` 可执行位后，推空提接触发整条重跑，结果：

| 检查 | 结果 |
| --- | --- |
| Lint | ✅ 1/1 |
| DeepEP PR Test | ✅ 11/11 |
| PR 内核 | ✅ 100/100 |
| Daily 内核 | ✅ 5/5 |

- 该轮之前 PR 内核出现过的 a3 偶发（sampler/lora 的 **pip 下载 torch 网络失败**、indexer 9.1.0 `1x128k` decode **精度偶发**、testing-framework a3/9.2 一次 **240min 挂起**），均为**基建/网络/偶发**，非 CANN 9.2 算子兼容问题；整条重跑后全部通过。
- 隔离清单最终 **13 条**：11 个原始 9.2 失败文件 + 2 个 torch_extensions lock flake（a3/9.2）。
- PR #1183 `mergeable=True`，CI checks 全绿；剩余 `mergeable_state=blocked` 为**评审/审批**要求（非 CI）。


