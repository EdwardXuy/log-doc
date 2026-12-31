# 精准测试插件 `lb-actions/precision-test` 需求说明（sgl-kernel-npu 接入）

> **文档目的**：向 `lb-actions/precision-test` 的运维与开发说明我们在下游 `sgl-project/sgl-kernel-npu` 接入精准测试时遇到的具体限制与需求。
> **重要前提**：我们**不要求合入我们的 PR**。已了解该插件被多个社区共用、由官方统一维护 main 分支；以下内容可作为**需求输入**，由官方评估后自行实现，我们随后把 pin 切到官方发布的新 tag。
> **读者**：插件运维 / 开发（无需了解 sgl-kernel-npu 细节，所有背景均已展开）。
> **文档时间**：2026-12-31

---

## 0. 一页速览（TL;DR）

| 项 | 内容 |
| --- | --- |
| 我们是谁 | `sgl-project/sgl-kernel-npu`（昇腾 NPU 上的 SGLang kernel 仓库）contributor，正在做**算子模块精准测试** |
| 下游现状 | P0「每日覆盖率基线」已在 [sgl-project/sgl-kernel-npu#1259](https://github.com/sgl-project/sgl-kernel-npu/pull/1259)，四条腿实测全绿 |
| 当前插件 pin | [`EdwardXuy/precision-test@e4e06bda`](https://github.com/EdwardXuy/precision-test/commit/e4e06bda7d448d4bf46c1efcfb6569207db14599)（我们 fork 的分支 [`fix/sgl-kernel-npu-selector`](https://github.com/EdwardXuy/precision-test/tree/fix/sgl-kernel-npu-selector)） |
| 为什么 pin fork | 上游 `main` 目前**无法识别本仓库的 Python 产品代码**，也缺 4 个我们需要的 output（详见 §3） |
| 需求条数 | **8 条**（R1–R8），其中 R1 / R2 / R3 是**阻塞级**（不解决则精准测试在本仓库无法产生任何收益） |
| 参考实现 | 两个已提交的参考 PR（**不要求合入**）：[lb-actions/precision-test#11](https://github.com/lb-actions/precision-test/pull/11)（通用修复）、[lb-actions/precision-test#12](https://github.com/lb-actions/precision-test/pull/12)（本仓库适配） |
| 期望交付 | 官方在 `main` 实现（可完全重写，不必沿用我们的代码）→ 发布新 tag → 我们把 pin 从 fork commit 切到该 tag |
| 兼容性诉求 | **默认行为不变**：新增能力要么是 additive（新 output），要么 opt-in（flag 默认关），避免影响其他社区 |

### 需求总表

| 编号 | 需求 | 优先级 | 默认行为是否变化 | 我们的参考实现 |
| --- | --- | --- | --- | --- |
| R1 | 识别 `python/sgl_kernel_npu/sgl_kernel_npu/**` 为产品代码 | **阻塞** | 否（仅新增前缀候选） | [#12](https://github.com/lb-actions/precision-test/pull/12) `src/repos/sglang_kernel.py`、`src/repos/base.py`、`src/change_detector.py` |
| R2 | csrc 静态映射入口改为**能力接口**，去掉硬编码 `repo_name == "sgl_kernel_npu"` | **阻塞** | 否（等价条件） | [#12](https://github.com/lb-actions/precision-test/pull/12) `src/cli.py`、`src/repos/base.py` |
| R3 | 推荐结果排除 `tests/python/deepep/**` 与 `tests/python/sgl_kernel_npu/**` | **阻塞** | 仅影响 sglang-kernel adapter | [#12](https://github.com/lb-actions/precision-test/pull/12) `src/repos/sglang_kernel.py`、`src/cli.py` |
| R4 | 新增 4 个 output：`test-list-file` / `test-count` / `full-run-required` / `infra-files` | 高 | 否（纯新增） | [#12](https://github.com/lb-actions/precision-test/pull/12) `action.yml`、`src/cli.py` |
| R5 | 算子注册点接受**任意 `torch_adapter*.cpp`**（不只固定文件名） | 高 | 会让此前 unmapped 的算子开始产生推荐（可能需分阶段） | [#11](https://github.com/lb-actions/precision-test/pull/11) `src/operators/operator_mapper.py` |
| R6 | **按改动路径**上报「无推荐」的文件（`uncovered-files`），避免混合改动被静默漏测 | 高 | 否（纯新增 output + 日志） | [#11](https://github.com/lb-actions/precision-test/pull/11) `src/test_selector.py`、`src/cli.py`、`action.yml` |
| R7 | 行级/函数级匹配为空时的**文件级兜底**，且 **opt-in（默认关）** | 中 | 否（默认关） | [#11](https://github.com/lb-actions/precision-test/pull/11) `src/test_selector.py`、`src/cli.py` |
| R8 | 请官方确认 3 个行为约定（deepep-only 是否强制全量、混合改动兜底口径、推荐过宽阈值） | 中 | 由官方决定 | 见 §2.8 |

---

## 1. 背景：我们在做什么

### 1.1 精准测试四阶段（我们内部口径）

| 阶段 | 内容 | 门禁行为 |
| --- | --- | --- |
| **P0** | 每天在 `main` 上全量采集覆盖率，产出「用例 → 覆盖了哪些产品代码行/函数」的映射表 `test_case_map.json`，发布到 OBS | 不变 |
| **P1** | 每个 PR 上用「diff + 基线」算出推荐用例清单，只出报告与 artifact | 不变（仍全量） |
| **P2** | 门禁只跑推荐用例 | 只跑推荐 |
| **P3** | 每日回放已合入 PR，输出「推荐 vs 实际」用于校准 | — |

插件在 **P0（`build-map`）** 和 **P1（推荐）** 两侧都被我们使用。

### 1.2 下游 PR #1259 现状（P0，已实测全绿）

- PR：[sgl-project/sgl-kernel-npu#1259](https://github.com/sgl-project/sgl-kernel-npu/pull/1259)（`ci(precision): add kernel coverage baseline workflow`）
- 新增文件：
  - workflow：[`kernel-coverage-baseline.yml`](https://github.com/EdwardXuy/sgl-kernel-npu/blob/ci/kernel-coverage-baseline/.github/workflows/kernel-coverage-baseline.yml)
  - 采集脚本：[`collect_python_coverage.py`](https://github.com/EdwardXuy/sgl-kernel-npu/blob/ci/kernel-coverage-baseline/scripts/ci/precision/collect_python_coverage.py)
- 矩阵：**4 条腿** = 芯片 `a3` / `950` × CANN `9.2.0` / `9.3.0`；各自独立构建 wheel、采集、建图。
- 采集方式：逐用例文件独立进程 `python -m coverage run --branch --parallel-mode --include=... -m pytest <file> -q --tb=short --enable-perf=false`（与门禁参数一致），只采**已安装 wheel**，不采仓库源码。
- 发布前 fail-closed 守卫（任一不满足则不发布、保留上一版基线）：用例数 ≥ 200、`coverage.xml` 非空、map 可解析且剔除 `__meta__` 后用例数 ≥ 200、空 entries ≤ 25、map 路径不得以 `sgl_kernel_npu/` 开头、OBS 上传失败即失败、采集中断时明确报错并上传诊断 artifact。
- 实测（run [52735922985](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/52735922985)，success）：

| 腿 | discovered | quarantine | 有覆盖 | 采集失败 | 超时 | map 用例 | 空 entries | 覆盖文件（去重） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9.2.0 / a3 | 257 | 1 | 256 | 0 | 0 | 256 | 11 | 661 |
| 9.2.0 / a5 | 257 | 1 | 256 | 0 | 0 | 256 | 12 | 681 |
| 9.3.0 / a3 | 257 | 1 | 256 | 0 | 0 | 256 | 11 | 645 |
| 9.3.0 / a5 | 257 | 3 | 254 | 0 | 0 | 254 | 12 | 663 |

- 动因：[#1265](https://github.com/sgl-project/sgl-kernel-npu/pull/1265) 合入后，PR 门禁 `pr-test-kernels.yml` 变成 **24 组 × 2 芯片 × 2 CANN = 96 个 job**；只要改动路径不落在某个测试组目录下就退化成全量 24 组。因此「每个 PR 触发 96 个任务」，精准测试是中期降低并发的唯一手段。
- 相关的 OBS 说明（已公开）：[SGL-Kernel-NPU-PR1259-精准测试基线OBS存储说明-2026-12-30.md](https://github.com/EdwardXuy/log-doc/blob/main/SGL-Kernel-NPU-PR1259-%E7%B2%BE%E5%87%86%E6%B5%8B%E8%AF%95%E5%9F%BA%E7%BA%BFOBS%E5%AD%98%E5%82%A8%E8%AF%B4%E6%98%8E-2026-12-30.md)

### 1.3 我们如何使用插件（当前调用方式）

在 workflow 中（见 [`kernel-coverage-baseline.yml`](https://github.com/EdwardXuy/sgl-kernel-npu/blob/ci/kernel-coverage-baseline/.github/workflows/kernel-coverage-baseline.yml)，搜索 `EdwardXuy/precision-test@`）：

```yaml
uses: EdwardXuy/precision-test@e4e06bda7d448d4bf46c1efcfb6569207db14599
with:
  repo: sglang-kernel          # 适配器
  build-map: true              # P0：只建图，不做推荐
  source-dir: covstub          # 源文件快照根（含 sgl_kernel_npu/ 一层）
  coverage-dir: coverage-out   # 覆盖率数据根（用例目录是仓库相对路径镜像）
  map-file: coverage-out/test_case_map.json
```

P1 侧（计划中，尚未接入）会额外使用推荐能力与新 output，并使用官方已改名的 **`--repo-root`**（原 `--operator-repo-root`，我们在 rebase 时发现上游已重命名）。

---

## 2. 需求明细

> 每条需求都给出：**上游现状 → 期望行为 → 参考实现 → 兼容性 → 验收方式**。
> 我们不要求沿用我们的实现方式；只要行为满足「期望行为」且满足「兼容性」，官方可以用任何写法。

### 2.1 R1（阻塞）识别本仓库的 Python 产品代码路径

- **上游现状**：adapter 中 `product_code_prefix = "sgl_kernel_npu/"`；`change_detector` 要求 `path.startswith(product_code_prefix)` 且为 `.py`；`normalize_changed_path` 只尝试剥 `product_code_prefix` 与 `{repo_name}/`。本仓库的 diff 路径形如 `python/sgl_kernel_npu/sgl_kernel_npu/...`，**全部被丢弃** → 覆盖率行级/函数级匹配（Action 2）恒为空。
- **期望行为**：允许 adapter 声明**额外的候选产品代码前缀**（或等价的路径归一化规则），使 `python/sgl_kernel_npu/sgl_kernel_npu/**` 被识别为产品代码，并归一化为 map key 形式（`sgl_kernel_npu/...`）。
- **参考实现**：[#12](https://github.com/lb-actions/precision-test/pull/12) —— `src/repos/base.py` 增加 `extra_product_code_prefixes` / `product_code_prefixes()` / `match_product_prefix()` / `product_code_path()`；`src/repos/sglang_kernel.py` 声明 `python/sgl_kernel_npu/sgl_kernel_npu/`；`src/change_detector.py` 的过滤、key 剥离、重命名与删除处理统一走 `match_product_prefix()`。
- **兼容性**：其他 adapter 不声明额外前缀 → 行为完全不变。
- **验收方式**：改动 `python/sgl_kernel_npu/sgl_kernel_npu/operators/xxx.py` 时能产出非空推荐；`test_case_map.json` 的 key 与归一化后的 diff 路径能对上。

### 2.2 R2（阻塞）csrc 静态映射入口改为能力接口

- **上游现状**：`src/cli.py` 用**硬编码** `adapter.repo_name == "sgl_kernel_npu"` 作为进入 csrc 算子映射的条件（不是能力接口），且必须传仓库根参数（上游已重命名为 `--repo-root`）。
- **期望行为**：改为**能力判断**（例如 adapter 提供 `supports_csrc_operator_mapping()`，默认 `False`），使「是否支持 csrc 静态映射」由 adapter 决定，而不是硬编码仓库名。
- **参考实现**：[#12](https://github.com/lb-actions/precision-test/pull/12) —— `src/repos/base.py` 增加 `supports_csrc_operator_mapping()`（默认 `False`），`src/repos/sglang_kernel.py` 返回 `True`，`src/cli.py` 用能力判断替换硬编码。
- **兼容性**：等价条件，其他 adapter 不受影响；我们已用「假 repo 名 + 能力方法」验证仍可正常映射与 INFRA 分类。
- **验收方式**：能力方法缺失时行为与今天一致（不进入 csrc 映射）；能力方法返回 `True` 时正常映射。

### 2.3 R3（阻塞）推荐结果排除非算子模块的测试根

- **上游现状**：推荐结果不排除 `tests/python/deepep/**` 与 `tests/python/sgl_kernel_npu/**`（我们的合成 e2e 显示上游基线会把它们推荐出来）。本仓库精准测试范围**仅算子模块**（`tests/python/operators` + `tests/python/framework`），deepep 有独立流水线。
- **期望行为**：adapter 可声明**排除的测试根**，推荐与 `test-list-file` 中不包含这些路径。
- **参考实现**：[#12](https://github.com/lb-actions/precision-test/pull/12) —— `src/repos/base.py` 增加 `exclude_test_roots` / `is_excluded_test()`；`src/repos/sglang_kernel.py` 声明 `tests/python/deepep/`、`tests/python/sgl_kernel_npu/`；`src/cli.py` 打印 `Excluded Tests` 并过滤。
- **兼容性**：仅影响声明了该配置的 adapter。
- **验收方式**：改 `csrc/deepep/**` 或 deepep 测试时，推荐中不出现 deepep 用例。

### 2.4 R4（高）新增 4 个 output

- **上游现状**：`action.yml` 没有以下 output：`test-list-file`、`test-count`、`full-run-required`、`infra-files`。
- **期望行为**：新增这 4 个 output，语义如下：

| output | 语义 |
| --- | --- |
| `test-list-file` | 推荐用例清单文件路径（可直接喂给门禁脚本） |
| `test-count` | 推荐用例数 |
| `full-run-required` | 是否必须全量跑（`true` 时下游不做裁剪） |
| `infra-files` | 被判定为 INFRA（未映射 / 无测试）的改动文件，格式 `<path>:<reason>`，逗号分隔 |

- **参考实现**：[#12](https://github.com/lb-actions/precision-test/pull/12) —— `action.yml` 声明 + `src/cli.py` 写 `GITHUB_OUTPUT`；`full_run_required = bool(infra_files) or not test_names`。
- **兼容性**：纯新增，不影响现有 output。
- **验收方式**：在 GitHub Actions 中能读到这 4 个值；空推荐时 `full-run-required=true`。

### 2.5 R5（高）算子注册点接受任意 `torch_adapter*.cpp`

- **上游现状**：`operator_mapper` 只读取固定文件名 `torch_adapter.cpp`。例如 `qsa_prefill` 用 `torch_adapter_prepare.cpp` / `torch_adapter_runs.cpp` 注册 `m.def`，**映射不到任何算子**（我们的合成用例中上游基线对该目录召回 0 个用例）。
- **期望行为**：算子目录下**所有 `torch_adapter*.cpp`** 都视为注册点，`m.def` 名合并（稳定去重）；没有 adapter 文件的目录保持 unmapped；`data_move` 用同一规则。
- **参考实现**：[#11](https://github.com/lb-actions/precision-test/pull/11) —— `src/operators/operator_mapper.py` 新增 `adapter_files()` / `parse_dir_adapter_ops()`，`parse_cmake_registrations()` 与 `build_dir_ops()` 合并所有 `torch_adapter*.cpp`。
- **兼容性 / 影响面**：默认行为会变化 —— **此前 unmapped 的算子开始产生 csrc 推荐**（推荐变多）。若官方希望保守，可作为独立阶段或加开关。
- **验收方式**：`torch_adapter_prepare.cpp` + `torch_adapter_runs.cpp` 的目录能映射出两个 `m.def` 名并召回对应用例。

### 2.6 R6（高）按改动路径上报「无推荐」的文件

- **上游现状**：只要**整体**推荐非空，就不会触发全量兜底；因此「一个 PR 同时改了 A（无推荐）和 B（有推荐）」时，A 的用例**根本没跑**但门禁显示通过（静默漏测）。
- **期望行为**：推荐侧**按改动路径**跟踪，任何「完全没有推荐」的改动路径必须被显式上报（output `uncovered-files`，逗号分隔的 map-key 形式路径），不得被静默丢弃；下游据此强制全量。
- **参考实现**：[#11](https://github.com/lb-actions/precision-test/pull/11) —— `src/test_selector.py` 增加 `path_diagnostics` / `uncovered_paths`（Stage 4 按路径归因），`src/cli.py` 写 `uncovered-files` 并打印按路径的覆盖诊断日志，`action.yml` 声明 output。
- **兼容性**：纯新增 output + 日志，不改变现有推荐集合。
- **验收方式**：混合改动场景下 `uncovered-files` 非空且包含无推荐的路径。

### 2.7 R7（中）行级/函数级匹配为空时的文件级兜底（opt-in）

- **上游现状**：没有文件级兜底。Triton kernel 的函数体由 Triton 编译执行、**不作为 Python 代码运行**，coverage.py 采不到函数体，因此这类文件在 map 中只有 import / 装饰器等少量行 —— 改动 kernel 计算逻辑时**推荐为空**。我们在 A5 基线中统计到 **204 个 `@triton.jit` 函数没有任何函数体级覆盖**。
- **期望行为**：提供**可选**的文件级兜底：当某改动文件在行级/函数级匹配为空时，推荐「任何覆盖过该文件的用例」，并通过 output `file-level-fallback-files` 报告；**默认关闭**，避免改变其他社区的默认推荐结果。
- **参考实现**：[#11](https://github.com/lb-actions/precision-test/pull/11) —— `select_tests(..., enable_file_fallback=False)` 参数 + 新 CLI flag `--enable-file-fallback`（默认 `false`）；开启时输出 `file-level-fallback-files`。
- **兼容性**：默认关 = 与今天完全一致（我们已用合成 e2e 对比：flag 关时与上游基线推荐完全相同，且不写任何 step output）。
- **验收方式**：flag 关 → 推荐与今天一致；flag 开 → 仅对「行级/函数级为空」的文件追加文件级推荐，并在 `file-level-fallback-files` 中列出。

### 2.8 R8（中）请官方确认的 3 个行为约定

| 问题 | 我们的当前实现 | 希望官方明确 |
| --- | --- | --- |
| 纯 deepep 的 csrc 改动 | 推荐只有 deepep 用例 → 被排除 → `full-run-required=true`（保守全量） | 是否应强制全量？（我们倾向保守，但需要官方口径） |
| 混合改动（部分路径无推荐） | 通过 `uncovered-files` 上报，由下游分桶脚本强制全量 | 是否由插件直接置 `full-run-required=true`？ |
| 推荐过宽 | 下游分桶脚本按「命中组数 / active 组数 ≥ 60%」强制全量 | 插件是否需要内置类似阈值，还是永远交给下游？ |

---

## 3. 为什么我们现在必须 pin fork（上游 `main` 的具体限制）

我们用同一组合成输入对比了「上游 `main`」与「我们的分支」，差异集中在三类：

| 场景 | 上游 `main` 行为 | 我们期望 |
| --- | --- | --- |
| 改动 `python/sgl_kernel_npu/sgl_kernel_npu/**` | 不识别为产品代码，推荐为空 | 能识别并产出推荐 |
| 改动 `csrc/**`（可映射算子） | 需硬编码仓库名才进入映射；无 INFRA 分类、无 output | 能力接口 + INFRA 分类 + 4 个 output |
| 改动 `csrc/deepep/**` 或 deepep 测试 | 会推荐 deepep / `tests/python/sgl_kernel_npu` 用例 | 排除这些测试根 |
| 算子目录只有 `torch_adapter_prepare.cpp` / `torch_adapter_runs.cpp` | 召回 0 个用例 | 合并所有 `torch_adapter*.cpp` 的 `m.def` |
| 混合改动（A 无推荐 + B 有推荐） | 静默只跑 B | 上报 A（`uncovered-files`）→ 下游强制全量 |
| 只改 Triton kernel 计算逻辑 | 推荐为空 | 文件级兜底（opt-in）+ 上报未覆盖路径 |

因此 P0 阶段我们暂时 pin 到 fork commit（可复现、sha 固定），并在 §5 提供了两个参考 PR。

---

## 4. `cl-vv-h` 在 #1259 提出的三条意见（原文要点 + 我们的处理）

来源评论：[sgl-project/sgl-kernel-npu#1259#issuecomment-8215552023](https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8215552023)
我们的回复：[#issuecomment-8218700066](https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8218700066)

| # | 意见要点 | 我们的处理 | 状态 |
| --- | --- | --- | --- |
| 1 | **Triton**：A5 基线中 204 个 `@triton.jit` 函数没有任何函数体级覆盖，改 kernel 计算逻辑时匹配不到用例 | 插件侧新增**文件级兜底（opt-in）** + `file-level-fallback-files`；仍无覆盖时落到 `uncovered-files`（R7 / R6） | 已在 fork 实现（[#11](https://github.com/lb-actions/precision-test/pull/11)）；**下游 P1 才会真正启用** |
| 2 | **Ascend C 静态映射**只认固定 `torch_adapter.cpp`，`torch_adapter_prepare.cpp` / `torch_adapter_runs.cpp` 映射不到 | 改为接受所有 `torch_adapter*.cpp`，`m.def` 名合并（R5） | 已在 fork 实现（[#11](https://github.com/lb-actions/precision-test/pull/11)） |
| 3 | **混合改动**被静默漏测：整体推荐非空就不全量，导致未覆盖路径的用例没跑 | 插件按路径跟踪并上报 `uncovered-files`（R6）；「据此强制全量」这一步属于 P1 的分桶脚本 | 插件侧已实现；**门禁侧兜底待 P1** |

> 说明：以上三条的插件侧修复在 P0 阶段**不会被实际执行**（P0 只用 `build-map`），我们只用合成输入验证过；「把 `uncovered-files` 变成强制全量」需要 P1 引入推荐链路后才能接上。

同 PR 的其他评审意见（已在本仓库侧修复，与插件无关，供参考）：
[shun8686 的 review](https://github.com/sgl-project/sgl-kernel-npu/pull/1259#pullrequestreview-3483876298)、
[Todobe 的评论](https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8215021656)、
我们的汇总回复 [#issuecomment-8217046366](https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8217046366)、
验证结果 [#issuecomment-8234307003](https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8234307003)。

---

## 5. 我们的参考实现（fork 分支 + 两个参考 PR）

> **再次强调**：这两个 PR 只是**参考**，不要求合入。若官方不接受外部 PR，我们可以随时关闭它们。

### 5.1 当前 pin 的 fork 分支

- 分支：[`EdwardXuy/precision-test@fix/sgl-kernel-npu-selector`](https://github.com/EdwardXuy/precision-test/tree/fix/sgl-kernel-npu-selector)
- 提交：
  - [`0bc0b0d0`](https://github.com/EdwardXuy/precision-test/commit/0bc0b0d0c3add07edb52312fa946e2d96b499268) — sgl-kernel-npu Python 前缀支持 + INFRA 信号（对应 R1–R4）
  - [`e4e06bda`](https://github.com/EdwardXuy/precision-test/commit/e4e06bda7d448d4bf46c1efcfb6569207db14599) — `torch_adapter*.cpp` + 按路径的文件级兜底（对应 R5–R7）
- 改动文件（13 个）：`action.yml`、`src/{cli.py,test_selector.py,change_detector.py}`、`src/operators/operator_mapper.py`、`src/repos/{base.py,sglang_kernel.py}` 及 `dist/test_selector/` 下的同名镜像。

### 5.2 参考 PR-A（通用修复）— [lb-actions/precision-test#11](https://github.com/lb-actions/precision-test/pull/11)

- 分支：[`upstream/generic-selector-fixes`](https://github.com/EdwardXuy/precision-test/tree/upstream/generic-selector-fixes)，单提交 [`54e9ec4d`](https://github.com/EdwardXuy/precision-test/commit/54e9ec4dcd191f66b299713634b6a2789c8f5faf)，基于上游 `main`（`12f70d4`）
- diff：7 文件，+400 / −14
- 内容：`action.yml` 新增 `uncovered-files` / `file-level-fallback-files`；`src/cli.py` 新增 `--enable-file-fallback`（默认关）、按路径覆盖诊断日志、两个 output；`src/test_selector.py` 新增 `enable_file_fallback=False` 参数、`path_diagnostics` / `file_level_fallback_paths` / `uncovered_paths` 与 Stage 4 按路径归因；`src/operators/operator_mapper.py` 的 `adapter_files()` / `parse_dir_adapter_ops()`；`dist/test_selector/` 逐文件镜像。
- **不含**任何 sgl-kernel-npu 特定逻辑。

### 5.3 参考 PR-B（本仓库适配）— [lb-actions/precision-test#12](https://github.com/lb-actions/precision-test/pull/12)

- 分支：[`upstream/sgl-kernel-npu-adapter`](https://github.com/EdwardXuy/precision-test/tree/upstream/sgl-kernel-npu-adapter)，单提交 [`b9a10c2d`](https://github.com/EdwardXuy/precision-test/commit/b9a10c2dfc30888706fde26bec88710cc82edb42)，基于上游 `main`（`12f70d4`）
- diff：11 文件，+206 / −36
- 内容：`action.yml` 新增 4 个 output；`src/repos/base.py` 的 `extra_product_code_prefixes` / `exclude_test_roots` / `supports_csrc_operator_mapping()`（默认 `False`）与 `product_code_prefixes()` / `match_product_prefix()` / `product_code_path()` / `is_excluded_test()`；`src/repos/sglang_kernel.py` 声明额外前缀、排除根与能力；`src/change_detector.py` 统一走 `match_product_prefix()`；`src/cli.py` 能力门控替换硬编码仓库名、INFRA `unmapped` / `no-tests` 分类、`Excluded Tests` 过滤与 4 个 output；`src/test_selector.py` 通过 `adapter.product_code_path()` 取基线内容；`dist/test_selector/` 逐文件镜像。

### 5.4 两个 PR 的重叠与一个附带发现

- **重叠**：两个 PR 都在 `src/cli.py` 增加了 `import os` + `_write_github_output()`，并在 `action.yml` 末尾追加 outputs → **后合的那个需要一次很小的冲突解决**（两边描述里都已注明）。
- **附带发现**：上游已把 `--operator-repo-root` **重命名为 `--repo-root`**（我们在 rebase 时遇到并按新名对齐）。我们 P1 会使用新名。

---

## 6. 兼容性与影响面（我们的理解）

| 维度 | 我们的做法 / 结论 |
| --- | --- |
| 现有 inputs / outputs / CLI flag | **全部不变**（R1–R7 均为新增能力、additive output 或 opt-in flag） |
| `build-map` 行为 | 不变（我们用合成 sqlite coverage DB 回归验证过） |
| 其他社区 / 其他 adapter | R1–R4、R6、R7 需 adapter 显式声明或 flag 开启才生效；R5（`torch_adapter*.cpp`）**会改变默认推荐集合**（此前 unmapped 的算子开始产生推荐），若需要可分阶段或加开关 |
| 风险与回滚 | R7 flag 关闭即回到今天行为；R1–R4、R6 可通过不声明配置 / 不读新 output 完全回退 |
| 我们的 pin 策略 | 官方发布新 tag 后，我们把 workflow 中的 `uses: EdwardXuy/precision-test@e4e06bda...` 改为官方 tag，并**用四条腿实测复核**后再合入 |

---

## 7. 我们提供的验证证据

| 项 | 结果 |
| --- | --- |
| `npm ci` / `npx tsc --noEmit` | 两个分支均通过（exit 0） |
| `python -m py_compile`（全部改动文件） | 通过 |
| `src/` ↔ `dist/test_selector/` | 改动文件 sha256 逐个一致 |
| `pre-commit run --all-files` | 仅 `prettier` / `eslint` 失败，原因是仓库缺少 npm script（`format` / `lint:fix`），**既有问题**，与本次改动无关（我们只改 Python + YAML） |
| PR-A 合成用例 | 算子映射 16/16 通过（上游基线对 `torch_adapter_prepare.cpp` + `torch_adapter_runs.cpp` 目录召回 0）；selector 22 项通过；CLI e2e：flag 关 → 仅精确匹配且与上游基线一致、不写 step output；flag 开 → 文件级兜底生效并写 `file-level-fallback-files` |
| PR-B 合成用例 | 前缀识别 14/14 通过（上游基线失败 6 项）；CLI e2e（`--repo sglang-kernel`）：推荐正确、`infra-files` 正确、`full-run-required=true`、无 deepep / `tests/python/sgl_kernel_npu` 条目；能力门控用假 repo 名仍可映射与 INFRA 分类；`build-map` 合成 DB 回归正常 |
| 真实下游验证 | run [52735922985](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/52735922985)（四条腿 success）—— 注意：该 run 使用的是 **fork commit**，不是这两个 PR 分支 |

> 合成验证脚本目前只在我们本地（临时目录），如需复现我们可以整理成可直接运行的形式提供给官方。

---

## 8. 期望的交付方式与后续

1. 官方评估上述 R1–R8，在 `main` 实现（**可完全重写，不必沿用我们的代码**）；
2. 官方发布新 tag；
3. 我们把 [`kernel-coverage-baseline.yml`](https://github.com/EdwardXuy/sgl-kernel-npu/blob/ci/kernel-coverage-baseline/.github/workflows/kernel-coverage-baseline.yml) 中的 `uses: EdwardXuy/precision-test@e4e06bda...` 切到该 tag，并用四条腿实测复核；
4. 之后 P1（PR 侧推荐）会以同样方式 pin 官方 tag，并使用 `--repo-root` 与 `--enable-file-fallback`。

如需讨论，欢迎直接在 [sgl-project/sgl-kernel-npu#1259](https://github.com/sgl-project/sgl-kernel-npu/pull/1259) 留言，或在两个参考 PR 下留言。

---

## 附录 A：链接汇总（一键跳转）

| 名称 | 链接 |
| --- | --- |
| 下游 PR #1259（P0 每日基线） | https://github.com/sgl-project/sgl-kernel-npu/pull/1259 |
| 下游 workflow 文件 | https://github.com/EdwardXuy/sgl-kernel-npu/blob/ci/kernel-coverage-baseline/.github/workflows/kernel-coverage-baseline.yml |
| 下游采集脚本 | https://github.com/EdwardXuy/sgl-kernel-npu/blob/ci/kernel-coverage-baseline/scripts/ci/precision/collect_python_coverage.py |
| 下游验证 run（四腿全绿） | https://github.com/sgl-project/sgl-kernel-npu/actions/runs/52735922985 |
| 下游 #1265（96 job 背景） | https://github.com/sgl-project/sgl-kernel-npu/pull/1265 |
| `cl-vv-h` 三条意见 | https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8215552023 |
| 我们对 `cl-vv-h` 的回复 | https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8218700066 |
| `Todobe` 的评审意见 | https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8215021656 |
| `shun8686` 的 review | https://github.com/sgl-project/sgl-kernel-npu/pull/1259#pullrequestreview-3483876298 |
| 我们的评审汇总回复 | https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8217046366 |
| 我们的验证结果评论 | https://github.com/sgl-project/sgl-kernel-npu/pull/1259#issuecomment-8234307003 |
| OBS 存储说明（公开文档） | https://github.com/EdwardXuy/log-doc/blob/main/SGL-Kernel-NPU-PR1259-%E7%B2%BE%E5%87%86%E6%B5%8B%E8%AF%95%E5%9F%BA%E7%BA%BFOBS%E5%AD%98%E5%82%A8%E8%AF%B4%E6%98%8E-2026-12-30.md |
| 插件上游仓库 | https://github.com/lb-actions/precision-test |
| 我们的 fork 分支（当前 pin） | https://github.com/EdwardXuy/precision-test/tree/fix/sgl-kernel-npu-selector |
| 当前 pin 的 commit | https://github.com/EdwardXuy/precision-test/commit/e4e06bda7d448d4bf46c1efcfb6569207db14599 |
| 前一个 commit（适配器支持） | https://github.com/EdwardXuy/precision-test/commit/0bc0b0d0c3add07edb52312fa946e2d96b499268 |
| 参考 PR-A（通用修复） | https://github.com/lb-actions/precision-test/pull/11 |
| 参考 PR-B（本仓库适配） | https://github.com/lb-actions/precision-test/pull/12 |
| PR-A 分支 / commit | https://github.com/EdwardXuy/precision-test/tree/upstream/generic-selector-fixes · https://github.com/EdwardXuy/precision-test/commit/54e9ec4dcd191f66b299713634b6a2789c8f5faf |
| PR-B 分支 / commit | https://github.com/EdwardXuy/precision-test/tree/upstream/sgl-kernel-npu-adapter · https://github.com/EdwardXuy/precision-test/commit/b9a10c2dfc30888706fde26bec88710cc82edb42 |
| 相关回归（第三方发布脚本） | https://github.com/sgl-project/sgl-kernel-npu/pull/1341 · https://github.com/sgl-project/sgl-kernel-npu/pull/1394 |

## 附录 B：术语

| 术语 | 含义 |
| --- | --- |
| P0 / P1 / P2 / P3 | 精准测试四阶段：每日基线 / PR 侧只出推荐不改门禁 / 门禁只跑推荐 / 回放校准 |
| `test_case_map.json` | 「用例 → 覆盖的产品代码行/函数」映射表，P0 产物 |
| `covstub` | 源文件快照根目录（含 `sgl_kernel_npu/` 一层），供插件解析源文件 |
| INFRA | 判定为「基础设施 / 无法精准定位」的改动（csrc 未映射到任何算子、或算子无测试），下游强制全量 |
| 空 entries | map 中「覆盖文件为空」的用例（多为只测框架、不碰产品代码） |
| always-run 白名单 | 覆盖率匹配天然推荐不到的用例（如 `batch_invariant/*`），P1 计划强制运行 |
| quarantine | 与 `daily-test-kernels.yml` 的 `KERNEL_TEST_SKIP` 同步的跳过清单（`CANN|HARDWARE|path`） |

## 附录 C：关键数字速查

| 数字 | 含义 |
| --- | --- |
| 96 | #1265 后单次 PR 触发的门禁 job 数（24 组 × 2 芯片 × 2 CANN） |
| 4 | 基线腿数（a3 / 950 × CANN 9.2.0 / 9.3.0） |
| 254–256 | 每条腿实测「有覆盖数据」的用例数 |
| 200 / 25 | fail-closed 默认阈值（最少用例数 / 最多空 entries） |
| 204 | A5 基线中无函数体级覆盖的 `@triton.jit` 函数数 |
| 661 / 681 / 645 / 663 | 四条腿去重后的覆盖文件数 |
| 0 | map 路径前缀残留（`sgl_kernel_npu/` 开头） |
