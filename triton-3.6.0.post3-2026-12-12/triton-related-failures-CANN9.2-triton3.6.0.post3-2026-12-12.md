# Triton 相关失败专项跟踪（CANN 9.2.0 / triton-ascend 3.6.0）

> 生成日期：2026-12-12
> 范围：仅聚焦 CANN 9.2.0 下与 **triton-ascend 编译/运行**相关的失败用例
> 代码分支：`ci/kernel-cann-9.2`（PR #1142，**无隔离、全量**）
> 本轮 head：`6c5e7e15`（把 9.2 的 triton 从旧 dev 包切换为 `3.6.0.post3`）
> 说明：真正与 **triton-ascend 编译**相关的用例为 **3 个**（SIGSEGV / UB overflow / 编译时间爆炸），对应 3 张 DTS 单（`wutaosang` / `iforgetmyname` / `zhaozx-cn`）。`indexer/test_flash_prefill_bnsd_*` 的 **AICore 507015 是运行期算子问题、与 triton 版本无关**（升级前后一致），单列在文末，不计入 triton 用例。

---

## 1. 背景：CANN 9.2.0 与 triton 版本

- **CANN 9.2.0 对应 triton-ascend 3.6**（正确）。
- 安装入口：`scripts/prepare_kernel_tests.sh`（第 28–105 行），由 `pr-test-kernel-group.yml` / `daily-test-kernels.yml` 在装依赖后调用。
- 本轮之前（旧）：
  - 9.2 → `triton_ascend-3.6.0+dev20261105160244`（2026-11-05 的 dev 构建）
- 本轮之后（新）：
  - 9.2 → **`triton_ascend-3.6.0.post3`**（OBS 构建 `20261211215203`）
  - 并**先安装配套的 `cann_shmem-1.9.0`** 再装 triton（新包把 shmem 拆成独立 wheel）。
  - 采用 Python tag 动态匹配（当前镜像 `cp312`），覆盖 `aarch64` / `x86_64`。

---

## 2. 本轮如何验证（PR #1142 全量）

- 选 **PR #1142**（`ci/kernel-cann-9.2`）而非带隔离清单的分支：因为 #1142 **不跳过任何用例**，能真实暴露这些 triton 相关用例在新 triton 下的结果；且其 PR CI 走 `refs/pull/1142/merge`，已包含 main 上 `#1164` 的 pool_key_indexer 修复。
- 本轮 CI：
  - **PR 内核**：[run 48951110560](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110560)
  - **Daily**：[run 48951110432](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110432)
- 结果（撰写时）：PR 内核 100 job 中已完成 97，88 success / 9 failed（失败全为 9.2）；moe(a3) 与 Daily 仍在跑。

---

## 3. 3 个 triton 用例的逐条结果

### 3.1 SIGSEGV —— `attention/test_paged_mtp_attention.py`（950）
- 原提单：[dts-wutaosang-cann9.2-attention-paged-mtp.txt](https://github.com/EdwardXuy/log-doc/blob/main/dts-2026-12-11-cann9.2/dts-wutaosang-cann9.2-attention-paged-mtp.txt)
- 历史现象：BiShengIR MLIRCompilationError / SIGSEGV。
- 本轮 job：[attention (950, 9.2.0) job 150567908388](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110560/job/150567908388) —— **✅ success**
- **结论：新 triton 3.6.0.post3 已修复该 SIGSEGV。**

### 3.2 UB overflow —— `attention/test_paged_attention_sink_prefill.py`（a3）
- 原提单：[dts-iforgetmyname-cann9.2-attention-paged-sink-prefill.txt](https://github.com/EdwardXuy/log-doc/blob/main/dts-2026-12-11-cann9.2/dts-iforgetmyname-cann9.2-attention-paged-sink-prefill.txt)
- 历史现象：MLIR ub overflow。
- 本轮 job：[attention (a3, 9.2.0) job 150567908182](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110560/job/150567908182) —— **❌ failure**
- 本轮报错（未变）：
  ```text
  [ConvertLinalgIRToBinary] ub overflow, requires 2105344 bits while 1572864 bits available!
  Failed to run BiShengHIR pipeline
  ```
- **结论：非缺陷。** 按官方文档该算子 triton 实现仅 A5(arch35) 支持、A3(arch22) 未验证；A3 上 UB overflow 属预期，流水线在 A3 跳过该用例（`KERNEL_TEST_SKIP: 9.2.0|a3`），A5(950) 正常执行。

### 3.3 编译时间爆炸 —— `moe/lplb/test_lplb_solve_ipm.py`（a3 / 950）
- 原提单：[dts-zhaozx-cn-cann9.2-moe-lplb-ipm.txt](https://github.com/EdwardXuy/log-doc/blob/main/dts-2026-12-11-cann9.2/dts-zhaozx-cn-cann9.2-moe-lplb-ipm.txt)
- 历史现象：`tl.static_range` 全展开 48×82 LDL^T，编译时间爆炸（A5 单文件 54.5min、A3 79min 未结束）。
- 本轮 job：
  - [moe (950, 9.2.0) job 150567909796](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110560/job/150567909796) —— **❌ failure（但类型已变）**
  - moe (a3) job 仍在进行中（撰写时）。
- 本轮报错（**编译爆炸已消失，变为精度失败**）：
  ```text
  AssertionError: Tensor-likes are not close!
  Mismatched elements: 7 / 7 (100.0%)
  FAILED ...::test_solve_ipm_converging_instance
  ```
- **结论：编译时间爆炸已被新 triton 解决**（能正常编译、快速跑完），**但精度问题仍在**（源 #1049 实现，疑似返回 0.5 哨兵 / 不收敛）。建议该单更新为"编译已修复，精度待修"。
- **✅ 已验证修复（2026-12-12）**：#1188（zhaozx-cn，`Fix solve_ipm with ta3.6`）合入后，在 main(含#1188)+triton 3.6.0.post3 的 #1142 重跑（head `68f490f4`）中，`moe (a3, 9.2)` 与 `moe (950, 9.2)` 均 **success**，`test_lplb_solve_ipm.py` 通过。job：[a3 150644826939](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48975199516/job/150644826939)、[950 150644826918](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48975199516/job/150644826918)。

### 附（非 triton，不计入上述 3 个）：`indexer/test_flash_prefill_bnsd_indexer.py` + `..._with_topk_idx.py`（a3）
- 原提单：[dts-heziiop-cann9.2-indexer-flash-prefill.txt](https://github.com/EdwardXuy/log-doc/blob/main/dts-2026-12-11-cann9.2/dts-heziiop-cann9.2-indexer-flash-prefill.txt)
- 现象：**AICore 507015**（`rtDeviceSynchronizeWithTimeout ... aicore exception`），是**运行期算子**问题，非 triton 编译；新 triton 升级前后**表现一致**，故与 triton 版本无关。
- 本轮 job：[indexer (a3, 9.2.0) job 150567908826](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110560/job/150567908826) —— ❌（同前）
- **结论：需算子侧修正 UB 对齐/搬运，不在 triton 专项范围。**

---

## 4. 同一轮里的其他相关结果（供交叉参考）

| 用例 | 结果 | job | 说明 |
|---|---|---|---|
| `indexer/test_pool_key_indexer.py`（a3/950） | ✅ 已修复 | [indexer 950 job 150567908774](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110560/job/150567908774)；a3 见 job 150567908826 的失败清单已无它 | 由 main 上 `#1164` 修复，非 triton 因素 |
| `norm/test_split_qkv_rmsnorm_rope_pos_cache_half_npu.py`（a3） | ❌ 算子未适配（非 triton 缺陷） | [norm (a3, 9.2.0) job 150567909959](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110560/job/150567909959) | kernel `fp32_to_bf16_rne()` 用 `tl.cast(x, tl.uint32, bitcast=True)`；新 triton 3.6.0.post3 的 `dtype_guard` 不允许 uint32 cast，需算子改用 int32 |

---

## 5. 总结

- **新 triton 3.6.0.post3 的收益**：
  - `paged_mtp_attention`(950) 的 **SIGSEGV 已修复**；
  - `lplb_solve_ipm` 的 **编译时间爆炸已消除**（转为纯精度问题）。
- **非缺陷（A3 不支持该算子，按文档跳过）**：
  - `sink_prefill`(a3)：算子仅 A5 支持，A3 上 UB overflow 属预期 → 流水线在 A3 跳过（KERNEL_TEST_SKIP），A5 正常。
- **算子兼容性（非 triton 缺陷，需算子适配）**：
  - `norm/...pos_cache_half_npu.py`(a3)：kernel 用了新 triton 不允许的 `uint32` cast（建议算子改 `int32` 等价位运算；或该文件暂时隔离并提单）。

---

## 6. 建议后续

1. **DTS 更新**：
   - `dts-wutaosang`：标注"新 triton 3.6.0.post3 已修复（本轮 attention 950 通过）"。
   - `dts-zhaozx-cn`：标注"编译爆炸已修复，仍存在精度不收敛"。
   - `dts-iforgetmyname`：非缺陷（算子仅 A5 支持，A3 上按文档跳过该用例）；`dts-heziiop`（AICore 507015）与 triton 无关，另行跟踪。
2. **norm（算子适配，非 triton 缺陷）**：已提单给算子 owner（wenxuewuhd），建议把 `fp32_to_bf16_rne` 的 `tl.cast(x, tl.uint32, bitcast=True)` 改为 `tl.cast(x, tl.int32, bitcast=True)` 并用 `& -65536` 掩码（位运算等价）。
3. **是否采纳新 triton 入门**：收益明确（修 SIGSEGV、消除编译爆炸），代价是 norm 需适配；建议在修正 norm 后采纳。

---

## 附：链接汇总

- PR #1142：https://github.com/sgl-project/sgl-kernel-npu/pull/1142
- 本轮 PR 内核 run：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110560
- 本轮 Daily run：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/48951110432
- 相关 DTS 提单目录：https://github.com/EdwardXuy/log-doc/tree/main/dts-2026-12-11-cann9.2
