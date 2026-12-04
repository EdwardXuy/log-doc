# DeepEP 2026Q4 全量测试：两处用例问题分析报告

- 日期：2026-12-04
- 基线：`sgl-project/sgl-kernel-npu` `main@36bdc2e`
- 全量 CI 载体：[PR #1149](https://github.com/sgl-project/sgl-kernel-npu/pull/1149)（test-only，跑完关闭）
- 第二轮 run：[47241914570](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47241914570) / `33cb04d`
- 第一轮 run：[47085564270](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47085564270) / `55fff08`

## 0. 结论速览

| 项 | 结论 |
|---|---|
| 第二轮整体 | 除 `FullTest A5 SR` 外全部 job 绿：基线 A3/A2/A5/MegaMoe 全绿、lint 绿、A2 guards 绿、A3 MegaMoe 绿、A3 guards 绿、A5 MegaMoe 绿 |
| alltoall 修复 | **未生效**：4 条 2 进程 alltoall 仍全部失败（窗口从 500 调到 10000 无效）；主流水线 4 进程同配置全绿，差异点是 `--num-processes 2` |
| FP4 修复 | **生效**：`PASS=7 FAIL=0 KNOWN-FAIL=1`（bs256 全维顶格已转 known + 8 卡手工） |
| MegaMoe 负例修复 | **生效**：`FullTest A5 MegaMoe` job 绿（neg1/2/3 均按预期拒绝） |
| A3 窗口修复 | **生效**：`FullTest A3 MegaMoe` job 绿（experts1024、neg5 均通过） |
| A5 混跑精度 | **仍失败**：两轮均为 `diff≈1.75~1.79e-4 > 1e-4`；初步判断与 #1072 的修复对象不同，非 #1072 引入，需 A/B 确认 |
| A5 int8/bf16 拒绝层 | #998 后已变为测试脚本 `prepare_scene_weights` 的 `ValueError`，不是 CANN 平台拒绝；该负例是我们自己设计的 **TC_A5MEGAMOE_002 neg1/neg2**，仓库中没有对应用例文件 |

---

## 1. 第二轮 CI 结果（run 47241914570）

| job | 结果 |
|---|---|
| test-all-build-core (9.1.0 / 9.2.0) | ✅ / ✅ |
| test-all-build-moe (9.1.0 / 9.2.0) | ✅ / ✅ |
| test-deepep-a5 (9.1.0 / 9.2.0) | ✅ / ✅ |
| DeepEP MegaMoe (a3 / a5) | ✅ / ✅ |
| test-fulltest-a5-megamoe | ✅（修复生效） |
| test-fulltest-a3-megamoe | ✅（修复生效） |
| test-fulltest-a3-guards | ✅（LL ops 已转 known） |
| test-fulltest-a2-guards | ✅ |
| lint | ✅ |
| **test-fulltest-a5-sr** | ❌（alltoall 4 条 + mixed 1 条） |
| finish | ❌（随 A5 SR） |

A5 SR 分组汇总：

```text
A5 SiTU:            PASS=7  FAIL=0  KNOWN-FAIL=0
A5 FP4:             PASS=7  FAIL=0  KNOWN-FAIL=1
A5 K3:              PASS=15 FAIL=0  KNOWN-FAIL=0
A5 ant-migration:   PASS=5  FAIL=0  KNOWN-FAIL=1
A5 alltoall+spec:   PASS=3  FAIL=4  KNOWN-FAIL=0
A5 combine+mixed:   PASS=2  FAIL=1  KNOWN-FAIL=0
```

失败 job：[A5 SR / 144734861911](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47241914570/job/144734861911)

---

## 2. 问题一：A5 混跑 LL combine `diff=1.78e-4` 断言失败

### 2.1 现象

失败用例：`mixed_normal_and_ll`

命令（PR #1149 `test-fulltest-a5-sr` 的 `A5 combine-only and mixed` 步骤）：

```bash
HCCL_BUFFSIZE=5000 python3 tests/python/deepep/test_normal_and_low_latency.py \
  --num-processes 4 \
  --normal-num-tokens 512 \
  --low-latency-num-tokens 256 \
  --test-loop 100
```

两轮实测：

| run | diff | 断言 |
|---|---|---|
| 47085564270（第一轮） | `0.00017517805099487305` | `diff < 1e-4` 失败 |
| 47241914570（第二轮） | `0.00017851591110229492` | `diff < 1e-4` 失败 |

调用栈：

```text
test_normal_and_low_latency.py:166 test_loop
  -> test_normal_and_low_latency.py:95  low_latency_test
     assert diff < 1e-4, f"Error: {diff=}"
```

代码位置：
- [test_normal_and_low_latency.py#L46](https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/deepep/test_normal_and_low_latency.py#L46) —— `dispatch_use_fp8 = True`（硬编码）
- [test_normal_and_low_latency.py#L95](https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/deepep/test_normal_and_low_latency.py#L95) —— `assert diff < 1e-4`

### 2.2 与 #1072 / #1073 的关系

- PR [#1072](https://github.com/sgl-project/sgl-kernel-npu/pull/1072)（merged 2026-11-23，commit [9714c64](https://github.com/sgl-project/sgl-kernel-npu/commit/9714c6468a9e1b604a7faa738f6c60f589b20f17)）修复 issue [#1073](https://github.com/sgl-project/sgl-kernel-npu/issues/1073)。
- #1072 的唯一内核改动在 `csrc/deepep/ops/op_kernel/moe_distribute_combine_v2_a5.h` 的 `IsAsyncCombinePath()`：

```cpp
if constexpr (!IsInt8Quant && !IsMxfp8Quant && std::is_same_v<XType, bfloat16_t>) {
    return false;   // bf16 非量化 combine 强制走同步路径，避免逐专家 BF16 提前舍入
}
```

- 本用例的 `dispatch_use_fp8=True`，dispatch 后经 `per_token_cast_back` 转回 bf16 再 combine；combine 阶段是 bf16、非 int8/mxfp8，**理论上会命中 #1072 的新分支**，走同步路径。
- 但两轮 diff 稳定在 `1.75~1.79e-4`，**没有因 #1072 改善到 1e-4 以内**。因此：
  1. 不能认定该失败是 #1072 引入的（#1072 只会减少 combine 逐专家提前舍入的误差）；
  2. 更可能是 **FP8 dispatch 的量化误差**在 A5 路径上本就有 ~1.8e-4，或 #1072 未覆盖到该组合（例如模板参数 `IsMxfp8Quant` 的实例化与预期不同）；
  3. 需要 A/B 实验才能下最终结论（见 2.4）。

> 注意：A3 的同一脚本在 main 流水线是绿的，A5 4 卡为红；这说明差异在 A5 的 FP8 dispatch/combine 路径，而不是通用的 `calc_diff` 口径。

### 2.3 该用例属于哪个 SR

**不属于本季任一 SR 的验收用例。**

- 它来自上一版本全量 PR [#795](https://github.com/sgl-project/sgl-kernel-npu/pull/795) 的 “A5 mixed normal + low-latency” 场景，本季被原样纳入 PR #1149 作为回归项。
- 功能归属：**【A5】DeepEP 支持 A5 Server/PoD 下 Normal / Low_Latency 模式 Dispatch/Combine**（即 `DeepepA5功能` / `DeepEP_A5极限规格` 这条 A5 平台功能基线），不是 K3、MegaMoe、SiTU、FP4、alltoall 量化等 Q4 SR。
- 对接人：issue #1073 / PR #1072 作者 **探照灯**（GitHub `1329009851`），以及 A5 low-latency combine 模块 owner。

### 2.4 建议的确认实验

1. **隔离 dispatch 量化误差**：临时把 `low_latency_test` 的 `dispatch_use_fp8` 改为 `False`（或复制一份脚本），同参数跑 4 卡；若 diff 降到 <1e-5，则 1.8e-4 主要来自 FP8 dispatch，而非 combine。
2. **验证 #1072 的修复面**：在 A5 4 卡跑 #1072 新增的 [test_cancellation_precision.py](https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/deepep/test_cancellation_precision.py)，确认 bf16 非量化 combine 已经符合预期。
3. **A/B 对照**：分别用 `9714c64`（含 #1072）与其父提交编译，同机同时段跑本 mixed 用例，比较 diff；若父提交也约 1.8e-4，则可排除 #1072。
4. 若确认是 A5 FP8 dispatch 的固有误差，应评估 `1e-4` 断言是否适用于 A5 mixed（该脚本原本为 A3 设计），再决定调阈值还是提缺陷。

---

## 3. 问题二：A5 int8/bf16 拒绝层已变为 Python ValueError

### 3.1 结论：这是我们自己设计的负例，不是仓库已有用例

- 用例编号：`TC_A5MEGAMOE_002` 的 **neg1（A5+int8）** 和 **neg2（A5+bf16）**。
- 设计文件（本地，不在仓库）：
  `d:\用例设计\2026-1230deepep\IR  DeepEP-Ascend MOE大融合支持KIMI K3模型\A5 MegaMoe\【A5】DeepEP-Ascend 大融合算子支持megaMoe测试用例.xlsx`
- 生成脚本：同目录 `gen_a5megamoe_testcases.py`；导图树：`a5megamoe_mindmap_tree.py`。
- 仓库 `tests/python/deepep/` 下**没有**对应的负例文件；`test_mega_moe.py` 只有正向参数面，没有 `int8/bf16` 负例。

### 3.2 代码证据：#998 后的分层

[test_mega_moe.py#L1827](https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/deepep/test_mega_moe.py#L1827) 的 `test_main`：

```python
if args.quant_mode in A5_QUANT_MODES:
    run_a5_scenes(...)   # 只有 4 种 mx_* 进入 A5 路径
    return
...
weights = prepare_scene_weights(..., args.quant_mode, ...)  # 其余走 A3 路径
```

[test_mega_moe.py#L722](https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/deepep/test_mega_moe.py#L722)：

```python
def prepare_scene_weights(..., quant_mode: str, ...):
    if quant_mode not in A3_QUANT_MODES:
        raise ValueError(
            f"Unsupported quant_mode={quant_mode!r}; expected one of "
            f"{A3_QUANT_MODES}."
        )
```

`A3_QUANT_MODES = ("w4a8", "w8a8")`，因此：
- `--quant-mode int8` → 不在 A5 模式集合 → 走 A3 分支 → `prepare_scene_weights` 抛 `ValueError: Unsupported quant_mode='int8'; expected one of ('w4a8', 'w8a8').`
- `--quant-mode bf16` → 同上，报 `Unsupported quant_mode='bf16' ...`

第二轮 A5 MegaMoe 负例日志实际输出：

```text
ValueError: Unsupported quant_mode='bf16'; expected one of ('w4a8', 'w8a8').
```

发生位置：进程已 spawn、进入 `test_main` 后、**尚未调用 MegaMoe 算子/HCCL 通信**。

> 因此原设计里“拦截在 CANN mega_moe 算子平台校验（设计文档声明 NotImplementedError）”已经不符合 #998 后的实现对 A5 的影响；这属于**测试脚本的参数防护层**，不是产品算子的平台拒绝。

### 3.3 需要对 TC_A5MEGAMOE_002 做的具体修改

| 字段 | 原内容 | 建议改为 |
|---|---|---|
| 用例名称 | `quant_mode扩展交叉拒绝与A3回归（负例矩阵，按#873实现分层：CLI argparse秒拒+CANN侧平台拒绝）` | `quant_mode扩展交叉拒绝与A3回归（负例矩阵，按#998实现分层：CLI argparse秒拒 / prepare_scene_weights ValueError / 平台侧拒绝）` |
| 前置条件 6 | 仅说明要注释 `choices` 行 | 保留，并补一句：注释 choices 后 int8/bf16 会进入 A3 分支，在 `prepare_scene_weights` 抛 ValueError，仍未进入 MegaMoe 算子 |
| 前置条件 7 | quant_mode 映射表 | 保留；补 `A3_QUANT_MODES=("w4a8","w8a8")`、`A5_QUANT_MODES=(mx_fp8_e4m3,mx_fp8_e5m2,mx_fp4_e2m1,mx_fp8_e4m3_w4)` |
| S1/S2 命令 | 不变 | 不变（仍需临时注释 choices） |
| E1（neg1 A5+int8） | “CANN mega_moe 算子平台校验明确拒绝（NotImplementedError）” | “进程 spawn 后在 `prepare_scene_weights` 抛 `ValueError: Unsupported quant_mode='int8'; expected one of ('w4a8','w8a8')`；退出码 1；未进入 MegaMoe 算子/HCCL；报错原文留档” |
| E2（neg2 A5+bf16） | 同上 | 同上，引用 `'bf16'` 的实际报错原文 |
| E3（neg3 未知取值） | argparse invalid choice 秒拒 | 不变 |
| E4（neg4 A3+mx） | CANN 平台校验拒绝 | 保留“平台侧拒绝”表述，但建议实测并记录实际层级（Python/CANN）后再定稿 |
| E5（neg5 A3 w4a8） | A3 既有行为回归 | 不变 |

配套同步修改：
1. `【A5】...测试用例.xlsx` 的 `A5 MegaMoe测试用例` sheet 与 `测试说明` sheet；
2. `gen_a5megamoe_testcases.py`（唯一数据源，改后重跑生成 xlsx）；
3. `a5megamoe_mindmap_tree.py` 对应节点（异常处理/负例分层）；
4. `A5-MegaMoe测试脚本深度分析.md` 的 quant_mode 拒绝层说明；
5. PR #1149 的 `A5 MegaMoe TC002 rejection negatives` 步骤注释（命令不变，仍用 `run_expect_fail`）；
6. `SR用例CI验证现状.xlsx` 中该负例的结论。

### 3.4 是否需要单独提 PR

- **不需要**：这是本地测试设计负例，仓库没有对应用例文件；修改 xlsx/gen 脚本不会触发任何 CI。
- 如果将来要把这个负例固化为仓库测试：
  - 修改/新增 `tests/python/deepep/**` 会命中 `pr-test-deepep-npu.yml` 的 paths（`tests/python/deepep**`），**会触发** PR 流水线；
  - 但**新测试只有被某个 workflow step 调用才会执行**，否则只是 lint/构建跑一遍；
  - 不建议为了这个测试脚本层的 ValueError 往 main 加负例代码（它验证的是测试 harness 的参数防护，不是产品 API 行为）。

---

## 4. 附：alltoall 2 进程仍失败（第二轮新增结论）

- 修复动作：`HCCL_BUFFSIZE` 由 500 → 10000。
- 结果：**4 条仍全部失败**（`alltoall_tc001_normal_mxfp8/normal_mxfp4/ll_mxfp8/ll_mxfp4`）；互斥负例与 A5 极限 normal 通过。
- 对比：main 常驻 A5 job 的同脚本同量化配置用 `--num-processes 4`，本轮全绿；新增全量步骤用设计中的 `--num-processes 2`，全部失败。
- 初步判断：差异点是 2 进程；`test_normal_alltoall.py` / `test_ll_alltoall.py` 的 2 进程形态在 main 无先例（#971 也从未跑过）。
- 建议：全量 CI 改用 `--num-processes 4`（与主流水线一致，仍覆盖 normal/LL × mxfp8/mxfp4 矩阵）；若 SR 明确要求 2 进程，需单独提缺陷定位 `num_ranks=2` 的 alltoall 路径。

---

## 5. 相关链接汇总

### CI
- 全量 PR：#1149 — https://github.com/sgl-project/sgl-kernel-npu/pull/1149
- 第二轮 run：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47241914570
- 第二轮 A5 SR job：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47241914570/job/144734861911
- 第一轮 run：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47085564270
- 第一轮 A5 SR job：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47085564270/job/144180831963
- 第一轮 A5 MegaMoe job：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47085564270/job/144180831935
- 第一轮 A3 MegaMoe job：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47085564270/job/144180831878
- 第一轮 A3 guards job：https://github.com/sgl-project/sgl-kernel-npu/actions/runs/47085564270/job/144180831865

### 代码 / PR
- PR #1072 `[fix] bf16 ll combine early rounding`：https://github.com/sgl-project/sgl-kernel-npu/pull/1072
- Issue #1073 `BF16 Low-Latency Combine Precision Issue`：https://github.com/sgl-project/sgl-kernel-npu/issues/1073
- #1072 merge commit：https://github.com/sgl-project/sgl-kernel-npu/commit/9714c6468a9e1b604a7faa738f6c60f589b20f17
- PR #998 MegaMoe 统一重构：https://github.com/sgl-project/sgl-kernel-npu/pull/998
- #998 merge commit：https://github.com/sgl-project/sgl-kernel-npu/commit/e880732
- PR #795 上一版本全量载体：https://github.com/sgl-project/sgl-kernel-npu/pull/795
- PR #1019 A5 9.2 矩阵 + MegaMoe job：https://github.com/sgl-project/sgl-kernel-npu/pull/1019
- PR #1000 A5 LL alltoall 量化：https://github.com/sgl-project/sgl-kernel-npu/pull/1000
- PR #872 删除 `--quant-type`：https://github.com/sgl-project/sgl-kernel-npu/pull/872

### 代码位置
- `test_normal_and_low_latency.py` L46 / L95：https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/deepep/test_normal_and_low_latency.py#L46
- `test_mega_moe.py` L722：https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/deepep/test_mega_moe.py#L722
- `test_mega_moe.py` `test_main` 分支：https://github.com/sgl-project/sgl-kernel-npu/blob/main/tests/python/deepep/test_mega_moe.py#L1827
- `moe_distribute_combine_v2_a5.h`：https://github.com/sgl-project/sgl-kernel-npu/blob/main/csrc/deepep/ops/op_kernel/moe_distribute_combine_v2_a5.h
- PR 流水线 yml：https://github.com/sgl-project/sgl-kernel-npu/blob/main/.github/workflows/pr-test-deepep-npu.yml

---

## 6. 变更记录

| 日期 | 内容 |
|---|---|
| 2026-12-04 | 初版：第二轮结果、A5 mixed 精度分析、A5 int8/bf16 拒绝层说明、alltoall 2 进程结论 |
