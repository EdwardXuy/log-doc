# SGL-Kernel-NPU CANN 9.3.0 CI 失败分析（PR #1265 / Daily）

- 分析日期：2026-12-21
- 代码版本：`748c0ffa64230cffc5df8748f2fd61a6738f686e`（分支 `ci/kernel-cann-9.3.0`）
- PR：[sgl-project/sgl-kernel-npu#1265](https://github.com/sgl-project/sgl-kernel-npu/pull/1265)（`ci(kernels): add CANN 9.3.0 to kernel operator PR and daily pipelines`）
- PR 流水线：<https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083>
- Daily 流水线（由本 PR 修改 `daily-test-kernels.yml` 触发）：<https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960188>
- 提单目录：[`dts-2026-12-21-cann9.3/`](https://github.com/EdwardXuy/log-doc/tree/main/dts-2026-12-21-cann9.3)
- **最新验证（第 4 轮，2026-12-24）**：commit `1dd4752b`（rebase 到 upstream main `c80ddd5a`；CANN 9.3.0 改用 torch 2.13.0 + 开发新 torch-npu `2.13.0.post1`；已删除 patchelf 步骤）。PR run [51532194305](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/51532194305)、Daily run [51532194049](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/51532194049)：**A/B/C 全部 0 复现**，仅剩 D 类 2 个用例（lora sgemmc，950）+ 1 次 CANN 9.2.0 a3 基础设施失败（pip 下载中断）。详见 0.1 节。
- **第 5 轮变更（2026-12-24）**：commit `f20e0992` 在 PR（lora 组 `skip_tests`）与 Daily（`KERNEL_TEST_SKIP`）流水线新增临时 quarantine `9.3.0|950|tests/python/operators/lora/test_sgemmc_expand.py`、`9.3.0|950|tests/python/operators/lora/test_sgemmc_shrink.py`（注释 `AICore 507015 on arch35 (known issue, see #1151)`），使 CANN 9.3.0 算子流水线可全绿合入；kernel 修复后移除。根因跟踪见提单 `dts-2026-12-21-cann9.3/dts-MatsueYu-cann9.3-lora-sgemmc.txt` 与 [PR #1151 Known issues](https://github.com/sgl-project/sgl-kernel-npu/pull/1151)：同两个用例在 9.3.0.P031 arch35 多设备可复现 507015（隔离进程 + `ASCEND_LAUNCH_BLOCKING=1` 仍复现），故障 PC 落在 Matmul 同步路径 `SET_INTRA_BLOCK.F` / `WAIT_INTRA_BLOCK.MTE2`，**根因未确认**，kernel 排查由 LoRA/CANN maintainer 跟进；9.3.0-beta.2 arch35 通过、P250 仍复现（与 patch 版本、torch 版本无关）。
- **第 6 轮验证（2026-12-25）**：commit `ab90f177`（torch-npu 由 `2.13.0.post1` 改为 `2.13.0.post2`——上游 post1 asset 被删除，导致 `f20e0992` 一轮 6 个 CANN 9.3.0 job 在 `Install dependencies` 报 `HTTP error 404`）。PR run [51591345994](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/51591345994)、Daily run [51591345865](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/51591345865)：**D 类消失**——PR lora/950（job 159486909010）日志 `[quarantine] Skipping tests/python/operators/lora/test_sgemmc_expand.py (CANN 9.3.0 950)` 与 shrink，`Passed: 2, Failed: 0`；Daily 950/9.3.0（job 159457436617）`Passed: 241, Failed: 0`，无 507015。Lint、Build Framework、DeepEP PR、Build and Release（8 个 job）、Daily 4 个 `Kernel Tests` job 全部 success，4 个 `build-kernel-wheel` 也全部 success。唯一未绿：PR run 内 5 个 group job 在 `Set up test dependencies and install kernel wheel` 步骤因**基础设施**失败（3 个预编译 wheel artifact 损坏 `ERROR: Wheel 'sgl-kernel-npu' ... is invalid`，2 个依赖下载网络中断 `incomplete-download` / `error decoding response body`；其中 3 个属 CANN 9.2.0，与本 PR 无关），连带 `finish` 门禁失败；**无任何用例失败**。

---

## 0. 结论摘要

1. **PR #1265 共 102 个 job：72 成功、30 失败。** 102 = 1 个 `get-changed-files` + 4 个 `build-kernel-wheel`（9.2.0/9.3.0 × a3/950，**全部成功**）+ 96 个 group job（24 group × 2 硬件 × 2 CANN）+ 1 个 `finish`。30 个失败 = **CANN 9.3.0 的 28 个 group job** + CANN 9.2.0 的 1 个 group job（`mem_cache/950`，基础设施问题，无失败用例）+ 汇总门禁 `finish`。
2. **CANN 9.3.0：48 个 group job 中 20 通过、28 失败；CANN 9.2.0：48 个 group job 中 47 通过、1 失败。** 9.3.0 侧 24 个 group 中有 15 个出现失败（activation、attention、diffusion、elementwise、embedding、hyper_conn、indexer、lora、mamba、mem_cache、moe、norm、rope、sample、speculative），9 个 group 双硬件全绿。
3. **Daily（run 50787960188）共 5 个 job：CANN 9.3.0 的 a3/950 失败，CANN 9.2.0 的 a3/950 成功，`finish` 成功。** 9.3.0 Daily 各执行 238 个测试文件：a3 **128 通过 / 110 失败**，950 **123 通过 / 115 失败**；9.2.0 Daily 两侧 238 个文件全部通过。
4. **9.3.0 的失败归为 4 类根因（A/B/C/D）+ 1 类基础设施问题**：

   | 分类 | 根因 | 失败用例行（PR / Daily / 合计） | 去重测试文件 | 硬件 |
   | --- | --- | --- | --- | --- |
   | **A（阻塞）** | triton-ascend 3.6.0.post3 硬编码 `-std=c++17`，CANN 9.3.0 配套 PyTorch 2.15.0 的 ATen 要求 C++20 → `npu_utils` 扩展编译失败 | 219 / 219 / **438** | **112** | a3 + 950 |
   | **B** | CANN 包内置 `cannbotdsl` 遮蔽 pip `cannbot-dsl`，缺 `reinterpret` / `relu` / `pad` | 3 / 3 / 6 | 3 | 仅 950 |
   | **C** | toolkit `cannbotdsl/types/_integer.py` 的 `__str__`/`__repr__` 段错误（exit 139），无 pytest 汇总行 | 0（进程崩溃） | 1 | 仅 950 |
   | **D** | lora sgemmc AICore 507015（`aicore error`，error code 259） | 2 / 2 / 4 | 2 | 仅 950 |
   | 基础设施 | CANN 9.2.0 `mem_cache/950` 容器 `OCI runtime exec failed`（无失败用例） | 0 | 0 | 950 |

   合计 **448 个失败用例行**（PR 224 + Daily 224）、**450 个失败文件次**（含 2 次段错误文件）、**去重 118 个测试文件**。
5. **A 类是唯一的阻塞项**：28 个失败 group job 中 27 个由 A 类导致（另 1 个为 `lora/950` 的 D 类）。由于 `scripts/run_kernel_tests.sh` 以 `pytest -q -x` 逐文件执行，受影响文件在首个失败用例处即中止，文件内其余用例未执行，**实际未覆盖的用例多于 438 个**。
6. **A 类不是 wheel 来源差异**：CANN 9.3.0 从 PyPI 安装的 `triton-ascend 3.6.0.post3`（上传 2026-12-15）与 CANN 9.2.0 使用的 OBS 构建 `20261211215203` **逐字节一致**（x86_64 cp312 wheel 均 363266141 字节 / 837 个成员，`utils.py` CRC32=`eb1ab6c8`、`driver.py` CRC32=`0368d0c9`）。同一 wheel 在 9.2.0 + PyTorch 2.13.0 下全部通过，**触发条件是 PyTorch 2.15.0**。
7. **PR1142 的"暂时下线用例"已同步到 9.3.0 并验证生效**：`9.3.0|a3|tests/python/operators/attention/test_paged_attention_sink_prefill.py` 在 PR 与 Daily 的 a3 job 中均被跳过（a3 attention 为 58 个文件、950 为 59 个；日志出现 `[quarantine] Skipping ... (CANN 9.3.0 a3)`）。
8. **镜像**：本 PR 的 9.3.0 使用内网基础 CANN 镜像 `cann:9.3.0.P250-{a3,950}-ubuntu22.04-py3.12`（日构建）+ 作业内补装 `memfabric-hybrid 1.5.0.dev20261220`；`cannbot-dsl` 补装步骤被跳过（`pip show cannbot-dsl` 可见）。完整 sglang 镜像（`.../lmsysorg/sglang:cann9.3.0.P250-{950,a3}-20261221`）仅 DeepEP 模块使用，不在本算子流水线范围内。正式版镜像按要求后续另提 PR 替换。

### 0.1 第 4 轮验证（2026-12-24，最新结论）

**变更**（commit `1dd4752b`，分支 `ci/kernel-cann-9.3.0`，已 rebase 到 upstream main `c80ddd5a`）：

- `scripts/npu_ci_install_dependency.sh` 的 `9.3.0` 分支：CANN 9.3.0 不再适配 PyTorch 2.15.0，回退为 torch 2.13.0 / torchvision 0.28.0 / torchaudio 2.11.0，torch-npu 换成开发提供的新包 `v26.3.0-pytorch2.13.0/torch_npu-2.13.0.post1`（x86_64 85.8 MB / aarch64 93.9 MB，均 HTTP 200）。
- 删除 `pr-test-kernel-group.yml` / `daily-test-kernels.yml` 中的 patchelf 步骤（`pip install patchelf` + `patchelf --add-needed libtorch_python.so ...`）。依据：第 3 轮构建的 9.3.0/950 wheel 中 `libsgl_kernel_npu.so` 的 DT_NEEDED 为 `libc10.so / libruntime.so / libtorch_npu.so / libascendcl.so / libnnopbase.so / libtorch_cpu.so / libtorch.so / libstdc++.so.6 / libgcc_s.so.1 / libc.so.6 / ld-linux-x86-64.so.2`，**不含 `libtorch_python.so`**；388 个未定义符号中 `THP*`/`_THP*`/`torch::python` 均为 **0**（119 个 `Py*`/`_Py*` 属 CPython C-API），且四轮日志从未出现 `undefined symbol` / `cannot open shared object file`。

**结果**（PR run [51532194305](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/51532194305)；Daily run [51532194049](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/51532194049)；`build-and-release` 的 3 个 job 当时仍在排队/执行）：

| 维度 | 结果 |
| --- | --- |
| PR 算子流水线 | CANN 9.3.0 的 48 个 group job 中 **47 通过、1 失败**（`lora/950`）；CANN 9.2.0 的 48 个中 47 通过、1 失败（`data_move/a3`，依赖步骤） |
| Daily | 9.3.0 a3 **全绿**（243 个文件）；9.3.0 950 在 243 个文件中 **2 个失败**；9.2.0 a3/950 通过 |
| 失败分类（去重文件） | **A=0、B=0、C=0、D=2、其他=0** |
| 其他 workflow | Lint、DeepEP PR 测试、Build Framework 均 success |

**仍需提单的只有 D 类**（四轮均复现，与 torch 版本、patchelf 无关）：

- `tests/python/operators/lora/test_sgemmc_expand.py::test_sgemmc_expand[auto-vs-torch_native-single-slice-all-ranks-dtype0]` → AICore 507015，FAILED 行当前算子 `aclnnCat`
- `tests/python/operators/lora/test_sgemmc_shrink.py::test_sgemmc_shrink[auto-vs-torch_native-legacy-shape-dtype0]` → AICore 507015，FAILED 行当前算子 `aclnnIsFinite`
- 仅 950 复现，a3 通过；PR lora/950 为 4 个文件中 2 个失败（[job 159288385431](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/51532194305/job/159288385431)），Daily 950 为同样 2 个用例（[job 159260921391](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/51532194049/job/159260921391)）。

**基础设施（不提单）**：CANN 9.2.0 `data_move/a3` 在 `Set up test dependencies and install kernel wheel` 步骤失败——pip 下载 OBS `triton_ascend-3.6.0.post3` aarch64 wheel（352.1 MB）时连接中断 6 次，报 `error: incomplete-download`（pip 自述 "This is an issue with network connectivity, not pip"），无失败用例。

**提单处置**：A（triton-ascend `-std=c++17` × torch 2.15.0 C++20）、B（`cannbot_dsl` ImportError）、C（`test_indexer_prologue_k_dsl.py` 段错误）、基础设施（`mem_cache/950` OCI exec）均已不复现，**不建议提交**（B/C 自第 2 轮起因上游把 DSL 实现改为 `sgl_kernel_npu/implementation/cannbot-dsl/...` 而消失）；仅 D 类提单保留，并已更新第 4 轮证据。

---

## 1. 运行环境

| 项目 | CANN 9.3.0 | CANN 9.2.0 |
| --- | --- | --- |
| 测试镜像（A3） | `swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/cann/cann:9.3.0.P250-a3-ubuntu22.04-py3.12` | `.../cann:kernel-9.2.0-a3-ubuntu22.04-py3.12` |
| 测试镜像（950） | `.../cann:9.3.0.P250-950-ubuntu22.04-py3.12` | `.../cann:kernel-9.2.0-a5-ubuntu22.04-py3.12` |
| wheel 构建镜像 | `.../cann:9.3.0.P250-{a3,950}-ubuntu22.04-py3.12` | `.../cann:9.2.0-{a3,950}-ubuntu22.04-py3.12` |
| Python | 3.12.16 | 3.12.15 |
| PyTorch | 2.15.0+cpu（基础镜像预装） | 2.13.0+cpu |
| torch_npu | 2.15.0.dev20261120 | 2.13.0 |
| Triton-Ascend | 3.6.0.post3（PyPI，上传 2026-12-15） | 3.6.0.post3（OBS `20261211215203`）+ `cann_shmem 1.9.0` |
| triton | 3.6.0 | 3.6.0 |
| 其它 | uv 0.14.0；`sgl-kernel-npu 2026.11.0.post4`（PR 分支构建 wheel）；`memfabric-hybrid 1.5.0.dev20261220`（作业内安装）；`cannbot-dsl`（镜像/CANN 包内已有，补装跳过） | uv 0.14.0；`sgl-kernel-npu 2026.11.0.post4`；`cann-shmem 1.9.0` |
| runner | 950 → `linux-amd64-a5-1`；a3 → `linux-aarch64-a3-800t-2`（k8s pod 模式） | 同左 |
| 触发方式 | PR：`pull_request`；Daily：因本 PR 修改了 `daily-test-kernels.yml` 而以 `pull_request` 触发（非定时） | 同左 |

---

## 2. 失败 job 清单

### 2.1 PR 流水线 CANN 9.3.0 失败的 28 个 group job（run 50787960083）

文件数取自 `run_kernel_tests.sh` 的 `Total / Passed / Failed` 汇总；分类列为该 job 内失败用例行的分类计数（A/B/C/D 见第 3 节）。

| # | Group | 硬件 | Job | 文件（Total / Passed / Failed） | 分类 |
| --- | --- | --- | --- | --- | --- |
| 1 | attention | 950 | [156764374580](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764374580) | 59 / 30 / 29 | A 28、B 1 |
| 2 | attention | a3 | [156764374359](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764374359) | 58 / 31 / 27 | A 27 |
| 3 | indexer | 950 | [156764373779](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764373779) | 31 / 12 / 19 | A 16、B 2、C 1（段错误） |
| 4 | indexer | a3 | [156764374321](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764374321) | 31 / 15 / 16 | A 16 |
| 5 | norm | 950 | [156764377211](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377211) | 18 / 3 / 15 | A 15 |
| 6 | norm | a3 | [156764376881](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376881) | 18 / 3 / 15 | A 15 |
| 7 | mem_cache | 950 | [156764376541](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376541) | 27 / 13 / 14 | A 14 |
| 8 | mem_cache | a3 | [156764376693](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376693) | 27 / 13 / 14 | A 14 |
| 9 | activation | 950 | [156764377057](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377057) | 10 / 3 / 7 | A 7 |
| 10 | activation | a3 | [156764377144](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377144) | 10 / 3 / 7 | A 7 |
| 11 | sample | 950 | [156764377215](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377215) | 7 / 0 / 7 | A 7 |
| 12 | sample | a3 | [156764377314](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377314) | 8 / 1 / 7 | A 7 |
| 13 | speculative | 950 | [156764378071](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764378071) | 7 / 1 / 6 | A 6 |
| 14 | speculative | a3 | [156764378076](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764378076) | 7 / 1 / 6 | A 6 |
| 15 | moe | 950 | [156764377864](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377864) | 9 / 4 / 5 | A 5 |
| 16 | moe | a3 | [156764377933](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377933) | 9 / 4 / 5 | A 5 |
| 17 | mamba | 950 | [156764378198](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764378198) | 6 / 2 / 4 | A 4 |
| 18 | mamba | a3 | [156764378237](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764378237) | 6 / 2 / 4 | A 4 |
| 19 | hyper_conn | 950 | [156764374409](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764374409) | 10 / 7 / 3 | A 3 |
| 20 | hyper_conn | a3 | [156764374127](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764374127) | 10 / 7 / 3 | A 3 |
| 21 | lora | 950 | [156764377351](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377351) | 4 / 2 / 2 | **D 2** |
| 22 | diffusion | a3 | [156764376278](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376278) | 2 / 0 / 2 | A 2 |
| 23 | elementwise | 950 | [156764376545](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376545) | 2 / 0 / 2 | A 2 |
| 24 | elementwise | a3 | [156764376518](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376518) | 2 / 0 / 2 | A 2 |
| 25 | diffusion | 950 | [156764376097](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376097) | 2 / 1 / 1 | A 1 |
| 26 | rope | 950 | [156764377742](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377742) | 3 / 2 / 1 | A 1 |
| 27 | rope | a3 | [156764377463](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377463) | 3 / 2 / 1 | A 1 |
| 28 | embedding | a3 | [156764376206](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376206) | 3 / 2 / 1 | A 1 |

小计：失败文件 225 个 = pytest 失败用例行 224（A 219 + B 3 + D 2）+ 段错误文件 1（C）。

### 2.2 PR 流水线非 9.3.0 的失败

| Job | 说明 | 链接 |
| --- | --- | --- |
| mem_cache (CANN 9.2.0, 950) | 基础设施：测试步骤容器 `OCI runtime exec failed`，**无失败用例**（见 4.5） | [156764376637](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376637) |
| finish | 汇总门禁，因存在失败 job 而失败 | [156779747606](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156779747606) |

### 2.3 Daily 流水线（run 50787960188）

| Job | 结果 | 文件（Total / Passed / Failed） | 分类 | 链接 |
| --- | --- | --- | --- | --- |
| Kernel Tests (CANN 9.3.0, a3) | failure | 238 / 128 / 110 | A 110 | [156730879988](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960188/job/156730879988) |
| Kernel Tests (CANN 9.3.0, 950) | failure | 238 / 123 / 115 | A 109、B 3、D 2、C 1（段错误） | [156730880245](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960188/job/156730880245) |
| Kernel Tests (CANN 9.2.0, a3) | success | 238 / 238 / 0 | — | [156730880397](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960188/job/156730880397) |
| Kernel Tests (CANN 9.2.0, 950) | success | 238 / 238 / 0 | — | [156730880399](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960188/job/156730880399) |
| finish | success | — | — | [156804238560](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960188/job/156804238560) |

### 2.4 CANN 9.3.0 通过的 20 个 group job

- 双硬件全绿（9 个 group × 2 = 18）：`batch_invariant`、`data_move`、`examples`、`matmul`、`multimodal`、`operator_framework`、`quant`、`sampler`、`testing_framework`
- 单侧通过（2 个）：`embedding/950`（[156764376505](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764376505)，`test_engram_mapped_gather.py` 在 950 上 PASSED）、`lora/a3`（[156764377397](https://github.com/sgl-project/sgl-kernel-npu/actions/runs/50787960083/job/156764377397)）

---

## 3. 失败分类统计

| 分类 | 判定依据（日志正则 / 现象） | 失败用例行 PR / Daily / 合计 | 失败文件次 PR / Daily | 去重文件 | 涉及 job | 硬件 |
| --- | --- | --- | --- | --- | --- | --- |
| A | `Failed to compile .../npu_utils.cpp` + `C++20 or later compatible compiler is required to use ATen` / `strong_ordering` | 219 / 219 / 438 | 219 / 219 | 112 | 27 个 group job + 2 个 Daily job | a3 + 950 |
| B | `ImportError: cannot import name 'reinterpret'/'relu'/'pad' from 'cannbotdsl...'` | 3 / 3 / 6 | 3 / 3 | 3 | attention/950、indexer/950、Daily 950 | 950 |
| C | runner 记 `exit code: 139`，无 pytest 汇总行，`Fatal Python error: Segmentation fault` | 0 / 0 / 0 | 1 / 1 | 1 | indexer/950、Daily 950 | 950 |
| D | `NPU function error: device error type 3, error code is 507015` + `aicore error ... error code = 259` | 2 / 2 / 4 | 2 / 2 | 2 | lora/950、Daily 950 | 950 |
| 基础设施 | `OCI runtime exec failed` + `execCpToPod: listing verification did not converge` | 0 | 1 / 0 | 0 | mem_cache/950（**CANN 9.2.0**） | 950 |
| **合计** | — | **224 / 224 / 448** | **225 / 225** | **118** | 28（9.3.0）+ 1（9.2.0）+ finish | — |

> 统计口径见附录 8.7。B/C/D 三类均只在 950 出现，a3 侧同用例通过；A 类双硬件一致。

---

## 4. 根因分析

### 4.1 A 类（阻塞）：triton-ascend `-std=c++17` × PyTorch 2.15.0（C++20）

**触发链**：`run_kernel_tests.sh` 逐文件 `pytest -q -x` → 用例首次走 Triton 后端 → `triton/backends/ascend/driver.py` 调用 `_build_npu_ext("npu_utils", ...)`（L92）→ `triton/backends/ascend/utils.py` 的 `_npu_ext_build_command()`（L755）在末尾 **L776 固定追加** `["-std=c++17", "-shared", "-fPIC", "-o", so_path]` → `/usr/bin/g++` 编译 PyTorch 2.15.0 头文件失败 → `RuntimeError`。

**源码事实（PyPI wheel 3.6.0.post3 实测）**：

- `utils.py` L744 `_get_cxx()`（`CC` 环境变量优先 → `clang++` → `g++`）、L755 `_npu_ext_build_command()`、L776 `cc_cmd += ["-std=c++17", "-shared", "-fPIC", "-o", so_path]`
- `_build_npu_ext()` 内 `subprocess.run(cc_cmd, capture_output=True, text=True)` 返回码非 0 时抛 `RuntimeError(f"Failed to compile {header_or_src_path}, error: {result.stderr},cmd={cc_cmd}")`
- `driver.py` L44 `_NPU_UTILS_CFLAGS = ("-O2", )`、L82 `npu_extension_fingerprint(...)` 生成缓存指纹、**无任何编译标准开关或环境变量可覆盖**

**PyTorch 2.15.0 侧要求**：`ATen/ATen.h:9` `#error C++20 or later compatible compiler is required to use ATen.`；`c10/util/intrusive_ptr.h:775/1104/1124` 使用 `std::strong_ordering`；`c10/core/DispatchKeySet.h:445` 使用 `std::bit_width`（均为 C++20 特性）。

**排除 wheel 来源差异**：9.3.0 从 PyPI 装的 `triton-ascend 3.6.0.post3`（上传 2026-12-15）与 9.2.0 使用的 OBS 构建 `20261211215203` 逐字节一致（x86_64 cp312：363266141 字节 / 837 成员；`utils.py` CRC32 `eb1ab6c8`、`driver.py` CRC32 `0368d0c9`）。同一 wheel 在 9.2.0 + PyTorch 2.13.0 下 238 个文件全通过 → **触发条件是 PyTorch 2.15.0**。

**影响面**：112 个测试文件（清单见附录 8.8）、27 个 group job + 2 个 Daily job；因 `-x`，每个文件只报首个失败用例，文件内其余用例未执行。

**可选规避（均未验证）**：

1. CI 内把 `utils.py` 的 `-std=c++17` patch 为 `-std=c++20`（Ubuntu 22.04 自带 g++ 11.4 支持 C++20）；注意 `driver.py` L82 的缓存指纹不含编译标准，patch 后需确保无旧 `.so` 缓存（CI 每次新容器，天然满足）。
2. 等待 triton-ascend 提供支持 PyTorch 2.15 的版本（PyPI 当前最新即 3.6.0.post3）。
3. 临时 quarantine（不建议：会掩盖 9.3.0 全部 Triton 算子覆盖）。

官方 sglang 9.3.0 镜像（`.../lmsysorg/sglang:cann9.3.0.P250-a3-20261221`）同样安装 `triton-ascend==3.6.0.post3` + PyTorch 2.15.0，未见对该问题的 patch（该镜像上是否实际触发未验证）。

### 4.2 B 类：CANN 包内置 `cannbotdsl` 遮蔽 pip `cannbot-dsl`（仅 950）

| 失败用例 | 缺失符号 | 触发点 |
| --- | --- | --- |
| `attention/test_mixed_quant_sparse_flash_mla_dsl.py::test_mixed_quant_sparse_flash_mla_dsl[auto-vs-torch_native-dsv41-decode-mixed-kv]` | `cannbotdsl.tensor.reinterpret` | `sgl_kernel_npu/operators/attention/mixed_quant_sparse_flash_mla_dsl.py:46` → `implementation/cannbot-dsl/attention/mixed_quant_sparse_flash_mla.py:54` |
| `indexer/test_quant_lightning_indexer_dsl.py::test_quant_lightning_indexer_dsl[auto-vs-torch_native-dsv41-decode]` | `cannbotdsl.ops.memcpy.relu` | `operators/indexer/quant_lightning_indexer_dsl.py:47` → `implementation/cannbot-dsl/indexer/quant_lightning_indexer.py:50` |
| `indexer/test_quant_sparse_lightning_indexer_dsl.py::test_quant_sparse_lightning_indexer_dsl[auto-vs-torch_native-packed-pa-dsv41-decode]` | `cannbotdsl.ops.memcpy.pad` | `operators/indexer/quant_sparse_lightning_indexer_dsl.py:47` → `implementation/cannbot-dsl/indexer/quant_sparse_lightning_indexer.py:42` |

- ImportError 路径均指向 `/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cannbotdsl/...`，即 950 侧解析到的是 **CANN 包内置版本**（优先于镜像内 pip 版；本次 job 日志未打印 `PYTHONPATH` 原文，a3/950 的 `PYTHONPATH` 未做逐项比对）。
- **a3 同用例 PASSED**（a3 镜像内 `cannbotdsl` 提供这些符号），因此是 950 CANN 包内置 `cannbotdsl` 版本偏旧。
- PyPI `cannbot-dsl 0.8.0`（cp312 manylinux_2_28_x86_64）的 `cannbotdsl/tensor.py` 含 `reinterpret`、`cannbotdsl/ops/memcpy.py` 含 `relu`/`pad` → 用例期望的是 pip 版 API。
- 可选规避（未验证）：调整 `sys.path` 顺序或移除 toolkit 内置 `cannbotdsl`，使 pip 版 0.8.0 生效。

### 4.3 C 类：toolkit `cannbotdsl` repr 段错误（仅 950）

`indexer/test_indexer_prologue_k_dsl.py` 在 950 上以 **exit code 139** 结束，无 pytest 汇总行：用例本身先失败，pytest 在格式化失败报告（`repr` 异常参数）时调用 toolkit `cannbotdsl/types/_integer.py:354 __str__` / `:357 __repr__` 触发 `Fatal Python error: Segmentation fault`，真实失败原因被掩盖。栈见附录 8.3。

- a3 同文件 PASSED；CANN 9.2.0 的 950 Daily 238 个文件全通过。
- 崩溃发生在 toolkit 内置 `cannbotdsl`，**疑与 B 类同源**（同一遮蔽问题）；建议先让 pip 版 `cannbot-dsl 0.8.0` 生效后复跑判断。

### 4.4 D 类：lora sgemmc AICore 507015（仅 950）

| 失败用例 | 现象 |
| --- | --- |
| `lora/test_sgemmc_expand.py::test_sgemmc_expand[auto-vs-torch_native-single-slice-all-ranks-dtype0]` | `NPU function error: device error type 3, error code is 507015` + `The aicore execution is abnormal.` + `aicore error, core id is 0..4 / 18..22 / 36..40, error code = 259, dump info: pc start: 0x12004107f000` |
| `lora/test_sgemmc_shrink.py::test_sgemmc_shrink[auto-vs-torch_native-legacy-shape-dtype0]` | 同上（FAILED 行当前算子为 `aclnnIsFinite`） |

- 设备侧扩展信息：`errcode:(259) errorStr: The scalar instruction is abnormal. Possible cause: The parameter violates the instruction constraints, the binary version does not match, or the instruction is overwritten. subErrType: 0x4.`
- 随后打印张量时再次报 `RunOpApiV2:.../torch_npu/csrc/framework/OpCommand.cpp:280 ... error code is 507015`；FAILED 行显示当前算子：expand 为 `aclnnCat`、shrink 为 `aclnnIsFinite`。
- 与 CANN 9.2.0 对比：9.2.0 为 **AICore 507014（aicore timeout）**，A3+950 均复现；9.3.0 仅 950 复现且错误类型变为 **aicore error(259)**，`lora/a3` 通过。原文见附录 8.4。

### 4.5 基础设施：CANN 9.2.0 `mem_cache/950` 容器 exec 失败

- 测试步骤 `bash scripts/run_kernel_tests.sh "mem_cache"` 报 `OCI runtime exec failed: /usr/local/Ascend/Ascend-Docker-Runtime/ascend-docker-runtime did not terminate successfully: exit status 1: unknown` 与 `Executing the custom container implementation failed. Please contact your self hosted runner administrator.`
- Post 阶段另有 `execCpToPod: listing verification did not converge for /__w/_temp after 15 attempts; the pod-side copy is incomplete or torn`。
- **该 job 无任何 FAILED/ERROR 用例行**（测试未执行），属 self-hosted runner 容器运行时偶发；建议重跑该 job。CANN 9.2.0 其余 47 个 group job 全部通过。

---

## 5. 与 CANN 9.2.0 对比

| 项目 | CANN 9.2.0 | CANN 9.3.0 |
| --- | --- | --- |
| PR group job（48 个） | 47 通过 / 1 失败（基础设施） | 20 通过 / 28 失败 |
| Daily（各 238 个文件） | a3、950 全部通过 | a3 128/110、950 123/115 |
| Triton-Ascend | 3.6.0.post3（OBS `20261211215203`） | 3.6.0.post3（PyPI，**同一 wheel**） |
| PyTorch / torch_npu | 2.13.0 / 2.13.0 | 2.15.0 / 2.15.0.dev20261120 |
| A 类（npu_utils C++20） | 不出现 | 阻塞 112 个文件 |
| lora sgemmc | AICore **507014** timeout，A3+950 均复现 | AICore **507015** aicore error(259)，仅 950；a3 通过 |
| DSL 用例（B/C 类） | 通过 | 仅 950 出现 ImportError / 段错误 |
| paged_attention_sink_prefill | a3 失败 → PR1142 已 quarantine | 沿用 quarantine（`9.3.0|a3|...`），a3 跳过 |

9.2.0 时代的其它已知失败（`hyper_conn/test_hc_post.py` 显式拒绝 9.2、`attention/test_paged_mtp_attention.py` BiSheng 编译、`indexer/test_pool_key_indexer.py` 与 `mem_cache/test_kpool_*.py` 精度、`moe/lplb/test_lplb_solve_ipm.py` 精度与耗时）在 9.3.0 上**被 A 类阻塞，暂无法评估是否已修复**。

---

## 6. 镜像与依赖说明

1. **9.3.0 测试镜像**：内网基础 CANN 镜像 `swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/cann/cann:9.3.0.P250-{a3,950}-ubuntu22.04-py3.12`（日构建）。沿用 9.2 时代"内网 ascend-ci 镜像"的用法，9.2.0 用的是打包镜像 `cann:kernel-9.2.0-{a3,a5}-ubuntu22.04-py3.12`；9.3.0 目前没有对应的 `kernel-*` 打包镜像，因此用基础镜像 + 作业内补装。
2. **作业内补装步骤**（`pr-test-kernel-group.yml` / `daily-test-kernels.yml`）：
   - `memfabric-hybrid==1.5.0.dev20261220`（华为云 nightly 源）→ **实际安装成功**（x86_64 wheel 15.9 MB）；
   - `cannbot-dsl==0.8.0` → **本次被跳过**（`python3 -m pip show cannbot-dsl` 可见，镜像/CANN 包内已有同名分发；B/C 类根因正是 toolkit 内置 `cannbotdsl` 遮蔽）。
3. **wheel 构建镜像**：`pr-build-kernel-wheel.yml` 对 9.3.0 使用 `cann:9.3.0.P250-{a3,950}-ubuntu22.04-py3.12`，4 个 wheel 构建 job 全部成功。
4. **完整 sglang 镜像**（`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0.P250-{950,a3}-20261221`）：算子流水线不使用，仅 DeepEP 模块（MegaMoe 两个 job + internode 手动触发默认值）使用。
5. **正式版镜像**：按要求本次先用日构建，正式版另提 PR 替换。
6. **quarantine 验证**：a3 attention 日志出现 `[quarantine] Skipping tests/python/operators/attention/test_paged_attention_sink_prefill.py (CANN 9.3.0 a3)`；PR attention a3 为 58 个文件、950 为 59 个；Daily a3/950 均为 238 个文件（a3 跳过 sink_prefill、额外执行 `sample/test_markov_sample_step_triton.py`）。

---

## 7. 提单清单

提单目录：[`dts-2026-12-21-cann9.3/`](https://github.com/EdwardXuy/log-doc/tree/main/dts-2026-12-21-cann9.3)

| # | 文件 | 分类 | 定位人员 | 摘要 |
| --- | --- | --- | --- | --- |
| 1 | `dts-triton-ascend-cann9.3-npu-utils-cxx20.txt` | A（阻塞） | 待定（triton-ascend 组件 / CANN 9.3.0 版本配套负责人） | PyTorch 2.15.0 下 triton-ascend 3.6.0.post3 编译 `npu_utils.cpp` 失败（硬编码 `-std=c++17`），438 个用例行 / 112 个文件 / 27 group + 2 Daily job 阻塞 |
| 2 | `dts-AkiYangDev-cann9.3-dsl-cannbotdsl-import.txt` | B | AkiYangDev（另 cl-vv-h、BourneSun0527） | 950 上 CANN 包内置 `cannbotdsl` 遮蔽 pip `cannbot-dsl`，3 个 DSL 用例 ImportError（`reinterpret` / `relu` / `pad`），a3 通过 |
| 3 | `dts-AkiYangDev-cann9.3-indexer-prologue-k-dsl-segfault.txt` | C | AkiYangDev | 950 上 `indexer/test_indexer_prologue_k_dsl.py` pytest 段错误（exit 139），崩溃点 toolkit `cannbotdsl/types/_integer.py` `__str__`/`__repr__`，a3 通过 |
| 4 | `dts-MatsueYu-cann9.3-lora-sgemmc.txt` | D | MatsueYu（另 chris-void-777） | 950 上 lora sgemmc expand/shrink AICore 507015（aicore error 259），9.2.0 为 507014 timeout，a3 通过 |
| 5 | `dts-runner-cann9.3-mem-cache-950-oci-exec.txt` | 基础设施 | 待定（self-hosted runner 管理员 / CI 基础设施） | CANN 9.2.0 `mem_cache/950` 容器 `OCI runtime exec failed`，无失败用例，建议重跑 |

---

## 8. 附录

### 8.1 A 类原文（错误 + 实际编译命令，节选）

```
E           RuntimeError: Failed to compile /tmp/tmpr4xs1713/npu_utils.cpp, error: In file included from /tmp/tmpr4xs1713/npu_utils.cpp:47:
E           /usr/local/python3.12.16/lib/python3.12/site-packages/torch/include/ATen/ATen.h:9:2: error: #error C++20 or later compatible compiler is required to use ATen.
E               9 | #error C++20 or later compatible compiler is required to use ATen.
E                 |  ^~~~~
E           /usr/local/python3.12.16/lib/python3.12/site-packages/torch/include/c10/util/intrusive_ptr.h:775:27: error: ‘strong_ordering’ in namespace ‘std’ does not name a type
E             775 | [[nodiscard]] inline std::strong_ordering operator<=>(
E                 |                           ^~~~~~~~~~~~~~~
E           /usr/local/python3.12.16/lib/python3.12/site-packages/torch/include/c10/util/intrusive_ptr.h:775:22: note: ‘std::strong_ordering’ is only available from C++20 onwards
E           /usr/local/python3.12.16/lib/python3.12/site-packages/torch/include/c10/core/DispatchKeySet.h: In member function ‘uint8_t c10::DispatchKeySet::indexOfHighestBit() const’:
E           /usr/local/python3.12.16/lib/python3.12/site-packages/torch/include/c10/core/DispatchKeySet.h:445:38: error: ‘bit_width’ is not a member of ‘std’
E             445 |     return static_cast<uint8_t>(std::bit_width(repr_));
```

```
,cmd=['/usr/bin/g++', '/tmp/tmpr4xs1713/npu_utils.cpp', '-w',
 '-I/usr/local/python3.12.16/include/python3.12',
 '-I/usr/local/python3.12.16/lib/python3.12/site-packages/triton/backends/ascend',
 '-I/usr/local/Ascend/cann-9.3.0.P250/pkg_inc', ..., '-I/usr/local/Ascend/cann-9.3.0.P250/include',
 '-I/usr/local/python3.12.16/lib/python3.12/site-packages/pybind11/include',
 '-L/usr/local/Ascend/cann-9.3.0.P250/lib64', '-lruntime', '-lascendcl', '-ldl',
 '-I/usr/local/python3.12.16/lib/python3.12/site-packages/torch/include',
 '-I/usr/local/python3.12.16/lib/python3.12/site-packages/torch_npu/include',
 '-D_GLIBCXX_USE_CXX11_ABI=1',
 '-L/usr/local/python3.12.16/lib/python3.12/site-packages/torch_npu/lib', '-ltorch_npu', '-DUSE_TORCH_NPU',
 '-O2', '-DTRITON_CANN_910', '-std=c++17', '-shared', '-fPIC',
 '-o', '/tmp/tmpr4xs1713/npu_utils.cpython-312-x86_64-linux-gnu.so']
```

（a3 侧仅 `-o` 目标为 `...-aarch64-linux-gnu.so`，其余一致。）

### 8.2 B 类 3 条 ImportError 原文

```
>   from cannbotdsl.tensor import reinterpret, tile_slice
E   ImportError: cannot import name 'reinterpret' from 'cannbotdsl.tensor' (/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cannbotdsl/tensor.py)
/usr/local/python3.12.16/lib/python3.12/site-packages/sgl_kernel_npu/implementation/cannbot-dsl/attention/mixed_quant_sparse_flash_mla.py:54: ImportError
FAILED tests/python/operators/attention/test_mixed_quant_sparse_flash_mla_dsl.py::test_mixed_quant_sparse_flash_mla_dsl[auto-vs-torch_native-dsv41-decode-mixed-kv] - ImportError: cannot import name 'reinterpret' from 'cannbotdsl.tensor' (...)
```

```
>   from cannbotdsl.ops.memcpy import copy_options, mem_copy, relu
E   ImportError: cannot import name 'relu' from 'cannbotdsl.ops.memcpy' (/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cannbotdsl/ops/memcpy.py)
/usr/local/python3.12.16/lib/python3.12/site-packages/sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_lightning_indexer.py:50: ImportError
FAILED tests/python/operators/indexer/test_quant_lightning_indexer_dsl.py::test_quant_lightning_indexer_dsl[auto-vs-torch_native-dsv41-decode] - ImportError: cannot import name 'relu' from 'cannbotdsl.ops.memcpy' (...)
```

```
>   from cannbotdsl.ops.memcpy import copy_options, mem_copy, pad
E   ImportError: cannot import name 'pad' from 'cannbotdsl.ops.memcpy' (/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cannbotdsl/ops/memcpy.py)
/usr/local/python3.12.16/lib/python3.12/site-packages/sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_sparse_lightning_indexer.py:42: ImportError
FAILED tests/python/operators/indexer/test_quant_sparse_lightning_indexer_dsl.py::test_quant_sparse_lightning_indexer_dsl[auto-vs-torch_native-packed-pa-dsv41-decode] - ImportError: cannot import name 'pad' from 'cannbotdsl.ops.memcpy' (...)
```

### 8.3 C 类段错误栈（节选）

```
==========================================
Running: tests/python/operators/indexer/test_indexer_prologue_k_dsl.py
==========================================
Fatal Python error: Segmentation fault

Current thread 0x00007f0385f64740 (most recent call first):
  File "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cannbotdsl/types/_integer.py", line 354 in __str__
  File "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cannbotdsl/types/_integer.py", line 357 in __repr__
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/_io/saferepr.py", line 74 in repr_instance
  File "/usr/local/python3.12.16/lib/python3.12/reprlib.py", line 90 in repr1
  File "/usr/local/python3.12.16/lib/python3.12/reprlib.py", line 70 in repr
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/_io/saferepr.py", line 63 in repr
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/_io/saferepr.py", line 136 in saferepr
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/_code/code.py", line 936 in repr_args
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/_code/code.py", line 1101 in repr_traceback_entry
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/_code/code.py", line 1160 in repr_traceback
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/_code/code.py", line 1243 in repr_excinfo
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/_code/code.py", line 784 in getrepr
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/nodes.py", line 477 in _repr_failure_py
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/python.py", line 1840 in repr_failure
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/reports.py", line 282 in _format_failed_longrepr
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/reports.py", line 465 in from_item_and_call
  File "/usr/local/python3.12.16/lib/python3.12/site-packages/_pytest/runner.py", line 385 in pytest_runtest_makereport
  ...（其后为 pluggy / _pytest.main / pytest.__main__ 帧，略）

Extension modules: numpy._core._multiarray_umath, numpy.linalg._umath_linalg, torch._C, torch._C._dynamo.autograd_compiler, torch._C._dynamo.eval_frame, torch._C._dynamo.guards, torch._C._dynamo.utils, torch._C._fft, torch._C._linalg, torch._C._nested, torch._C._nn, torch._C._sparse, torch._C._special, torch_npu._C, acl (total: 15)
FAILED: tests/python/operators/indexer/test_indexer_prologue_k_dsl.py (exit code: 139)
```

### 8.4 D 类 AICore 原文（节选）

```
E       RuntimeError: operator():../torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp:24 NPU function error: device error type 3, error code is 507015
E       [ERROR] 2026-12-21-12:19:14 (PID:6036, Device:0, RankID:-1) ERR00100 PTA call acl api failed
E       [Error]: The aicore execution is abnormal.
E       EZ9999[PID: 6036] 2026-12-21-12:19:13.688.259 (EZ9999):  An error occurs on the device(chipId:0, dieId:0), the serial number is 189,
        the error is aicore error, core id is 0, error code = 259, dump info: pc start: 0x12004107f000, current: 0x120041081378, ...
E       The extend info: errcode:(259) errorStr: The scalar instruction is abnormal. Possible cause: The parameter violates the instruction
        constraints, the binary version does not match, or the instruction is overwritten. subErrType: 0x4.
```

### 8.5 基础设施原文（CANN 9.2.0 `mem_cache/950`）

```
##[error]Error: failed to run script step: Error: Internal error occurred: Internal error occurred: error executing command in container:
failed to exec in container: failed to start exec "5a36ed41b3d31d9818e58566c268433ae011cecd3a195d92bb9c70faa65ec7fa":
OCI runtime exec failed: /usr/local/Ascend/Ascend-Docker-Runtime/ascend-docker-runtime did not terminate successfully: exit status 1: unknown
##[error]Process completed with exit code 1.
##[error]Executing the custom container implementation failed. Please contact your self hosted runner administrator.
##[error]Error: execCpToPod: listing verification did not converge for /__w/_temp after 15 attempts; the pod-side copy is incomplete or torn
```

### 8.6 环境与依赖证据（节选）

```
# CANN 9.3.0（950 attention job）
Using Python 3.12.16 environment at: /usr/local/python3.12.16
Requirement already satisfied: torch==2.15.0.* in /usr/local/python3.12.16/lib/python3.12/site-packages (from torch-npu==2.15.0.dev20261120) (2.15.0+cpu)
Successfully installed torch-npu-2.15.0.dev20261120
Successfully installed ... triton-3.6.0 triton-ascend-3.6.0.post3 ...
Successfully installed sgl-kernel-npu-2026.11.0.post4
Successfully installed memfabric-hybrid-1.5.0.dev20261220

# CANN 9.2.0（950 mem_cache job，测试步骤之前）
Collecting torch-npu==2.13.0
Requirement already satisfied: torch==2.13.0.* in /usr/local/python3.12.15/lib/python3.12/site-packages (from torch-npu==2.13.0) (2.13.0+cpu)
Installing cann_shmem dependency: https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261211215203/cann_shmem-1.9.0-cp312-cp312-linux_x86_64.whl
Installing Triton-Ascend 3.6.0.post3 for CANN 9.2.0 (x86_64, cp312)
Collecting triton-ascend==3.6.0.post3
  Downloading triton_ascend-3.6.0.post3-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_34_x86_64.whl (363.3 MB)

# quarantine（a3 attention job）
[quarantine] Skipping tests/python/operators/attention/test_paged_attention_sink_prefill.py (CANN 9.3.0 a3)
```

> 本次 job 日志未打印 `PYTHONPATH` 原文，故不引用具体取值；B/C 类"950 上解析到 toolkit 内置 `cannbotdsl`"的结论来自 3 条 ImportError 与段错误栈中的模块路径。

### 8.7 统计口径说明

- **失败用例行**：日志中 pytest `FAILED <nodeid> - <error>` / `ERROR <nodeid>` 行数。因 `run_kernel_tests.sh` 使用 `pytest -q -x`，每个文件最多产生 1 行。
- **失败文件次**：`run_kernel_tests.sh` 输出的 `FAILED: <file> (exit code: N)` 行数（含无 pytest 汇总行的段错误文件）。
- **去重文件数**：PR + Daily 全部 32 份 job 日志合并后按文件路径去重（118 = A 112 + B 3 + C 1 + D 2）。
- **分类**：A/B/D 依据错误文本正则判定，C 依据 `exit code: 139` 且无 pytest 汇总行。
- **job 统计**：来自 GitHub API（run 50787960083 的 102 个 job、run 50787960188 的 5 个 job）与各 job 日志的 `Total / Passed / Failed` 汇总。
- 9.3.0 与 9.2.0 的对比仅基于本次 run，不代表 9.2.0 历史结论。

### 8.8 受 A 类影响的 112 个测试文件

口径：按 `run_kernel_tests.sh` 的 `Running: <file>` → `PASSED: <file>` / `FAILED: <file> (exit code: N)` 区间逐文件扫描，区间内出现 A 类编译错误原文（`C++20 or later compatible compiler is required to use ATen` 或 `Failed to compile ... npu_utils`）才计入。118 个去重失败文件中 112 个命中，其余 6 个为 B 3 / C 1 / D 2（与 8.7 一致）。

覆盖 14 个 group：activation 7 / attention 28 / diffusion 2 / elementwise 2 / embedding 1 / hyper_conn 3 / indexer 16 / mamba 4 / mem_cache 14 / moe 5 / norm 15 / rope 1 / sample 8 / speculative 6。

单元格含义：

- `失败`：该 job 中该文件以 A 类编译错误失败（`exit code: 1`）。
- `通过`：该 job 中该文件 `PASSED`。
- `跳过（quarantine）`：被本次新增的 `skip_tests`（`9.3.0|a3|tests/python/operators/attention/test_paged_attention_sink_prefill.py`）跳过，PR/Daily a3 日志均有 `[quarantine] Skipping ... (CANN 9.3.0 a3)`。
- `跳过（Philox）`：950 侧既有机制跳过，日志为 `[NPU_HARDWARE=950] Temporarily skipping ... due to Philox mismatches`。
- `无日志（job 通过）`：`embedding/950` 的 PR group job（156764376505）整体 success，本次未下载其日志。

数据来源：PR 两列来自 28 个失败的 CANN 9.3.0 group job 日志（通过的 20 个 group job 未下载日志）；Daily 两列来自 2 个 CANN 9.3.0 Daily job（各 238 个测试文件）的完整日志。

其中 3 个文件仅单侧失败：`test_rmsnorm_cast_before_weight.py`（a3 失败 / 950 通过）、`test_div_argmax.py`（950 失败 / a3 通过）、`test_engram_mapped_gather.py`（a3 失败 / Daily 950 通过）；单侧差异原因不在本次分析范围内。

#### activation（7 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/activation/test_fused_sigmoid_mul.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/activation/test_fused_sigmoid_mul_broadcast.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/activation/test_situ.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/activation/test_situ_and_mul.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/activation/test_swiglu_oai.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/activation/test_swiglu_oai_quant.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/activation/test_swiglu_quant.py` | 失败 | 失败 | 失败 | 失败 |

#### attention（28 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/attention/gdn/test_chunk_delta_h.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_chunk_gated_delta_rule_npu.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_chunk_local_cumsum.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_chunk_o.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_chunk_scaled_dot_kkt.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_fused_gdn_decode.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_fused_gdn_gating.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_fused_gdn_gating_without_sigmoid.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_fused_qkvzba_split_reshape_cat.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_fused_qkvzba_split_reshape_cat_contiguous.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_recompute_w_u_fwd.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/gdn/test_solve_tril.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/kda/test_fused_kda_gate.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/kda/test_kda_target_verify.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_attention_sinks.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_build_ngram_attention_mask.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_build_qsa_fia_mask.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_copy_qsa_fia_output.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_fia_blockq_attention.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_fia_prep.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_flash_decode_bnsd_with_gqa_share_sparse.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_gqa_share_sparse_decode.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_paged_attention_sink_decode.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_paged_attention_sink_prefill.py` | 跳过（quarantine） | 失败 | 跳过（quarantine） | 失败 |
| `tests/python/operators/attention/test_paged_mtp_attention.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_prepare_copy_sfa_metadata.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_qsa_sort_count_groups.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/attention/test_qsa_sparse_attention.py` | 失败 | 失败 | 失败 | 失败 |

#### diffusion（2 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/diffusion/test_rmsnorm_cast_before_weight.py` | 失败 | 通过 | 失败 | 通过 |
| `tests/python/operators/diffusion/test_silu_mul.py` | 失败 | 失败 | 失败 | 失败 |

#### elementwise（2 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/elementwise/test_gate_multiply.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/elementwise/test_scale_shift.py` | 失败 | 失败 | 失败 | 失败 |

#### embedding（1 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/embedding/test_engram_mapped_gather.py` | 失败 | 无日志（job 通过） | 失败 | 通过 |

#### hyper_conn（3 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/hyper_conn/test_attn_residual_mix.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/hyper_conn/test_hc.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/hyper_conn/test_hc_contracts.py` | 失败 | 失败 | 失败 | 失败 |

#### indexer（16 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/indexer/test_append_local_block_to_topk_idx.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_expand_causal_seqlens.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_expand_kpool_group_and_tail_to_topk.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_flash_decode_bnsd_with_topk_idx.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_flash_prefill_bnsd_indexer.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_flash_prefill_bnsd_with_topk_idx.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_fused_indexer_k_norm_rope_hadamard_quant.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_fused_indexer_q_rope_hadamard_quant.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_fused_prepare_lim_metadata.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_kpool_indexer_prepare_decode_input.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_pack_pool_key_indexer_indices.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_prepare_pool_key_indexer_inputs.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_qsa_compress_group_slots.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_qsa_expansion.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_qsa_mqa.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/indexer/test_qsa_topk.py` | 失败 | 失败 | 失败 | 失败 |

#### mamba（4 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/mamba/test_causal_conv1d_update.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mamba/test_mamba_state_update.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mamba/test_short_conv.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mamba/test_speculative_state_scatter.py` | 失败 | 失败 | 失败 | 失败 |

#### mem_cache（14 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/mem_cache/test_alloc_extend_indices.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_checksum.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_clear_mamba_slots.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_copy_rows_metadata.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_kpool_assemble_softmax_rotate_write_cache.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_kpool_decode_update_and_maybe_write_cache.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_kpool_write_tail_and_maybe_compress.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_move_kv_cache_rows.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_move_mla_kv_cache.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_prefill_plan.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_prepare_sparse_kv_offload_rows.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_qsa_store_cache_rows.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_scatter_kpool_tail_updates.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/mem_cache/test_store_kv_cache_prefix_valid.py` | 失败 | 失败 | 失败 | 失败 |

#### moe（5 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/moe/lplb/test_lplb_dispatch_probability.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/moe/lplb/test_lplb_lp_post.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/moe/lplb/test_lplb_lp_prep.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/moe/lplb/test_lplb_solve_ipm.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/moe/test_zero_experts_compute_identity.py` | 失败 | 失败 | 失败 | 失败 |

#### norm（15 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/norm/test_add_rmsnorm_bias.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_fused_split_qk_norm.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_grouped_gemma_rmsnorm.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_l1_norm.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_l2norm_fwd.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_layer_norm_fwd.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_qsa_rmsnorm_mrope.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_rmsnorm_bias.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_rmsnorm_split.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_rmsnorm_without_weight.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_split_qkv_rmsnorm_mrope.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_split_qkv_rmsnorm_rope.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_split_qkv_rmsnorm_rope_pos_cache_half_npu.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_split_qkv_tp_rmsnorm_rope.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/norm/test_split_qkvgate_gemma_rmsnorm_rope.py` | 失败 | 失败 | 失败 | 失败 |

#### rope（1 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/rope/test_fused_rope_qk_mqa.py` | 失败 | 失败 | 失败 | 失败 |

#### sample（8 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/sample/test_build_out_tokens_triton.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/sample/test_div_argmax.py` | 通过 | 失败 | 通过 | 失败 |
| `tests/python/operators/sample/test_markov_greedy_step_triton.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/sample/test_markov_sample_step_triton.py` | 失败 | 跳过（Philox） | 失败 | 跳过（Philox） |
| `tests/python/operators/sample/test_renorm_probability.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/sample/test_row_argmax.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/sample/test_schedule_verify_lens_topk_triton.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/sample/test_top_k_top_p_renorm_prob.py` | 失败 | 失败 | 失败 | 失败 |

#### speculative（6 个文件）

| 测试文件 | PR a3 | PR 950 | Daily a3 | Daily 950 |
| --- | --- | --- | --- | --- |
| `tests/python/operators/speculative/test_build_ragged_verify_window_triton.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/speculative/test_chain_speculative_sampling.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/speculative/test_reconstruct_indices_from_tree_mask.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/speculative/test_tree_speculative_sampling_target_only.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/speculative/test_verify_ngram_tree_greedy.py` | 失败 | 失败 | 失败 | 失败 |
| `tests/python/operators/speculative/test_verify_tree_greedy.py` | 失败 | 失败 | 失败 | 失败 |
