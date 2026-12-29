# A5 上 Qwen4（Qwen3.8-Flash-Next）PLE 端到端起服失败问题记录

> 日期：2026-12-29
> 测试 PR：<https://github.com/Ascend/sglang/pull/1622>（实验版，当前 head `9340d26866`，临时 workflow 尚未回退）
> 新增测试文件：
> - `test/registered/npu/basic_function/offloading/test_npu_ple_offload_e2e_a3.py`
> - `test/registered/npu/basic_function/offloading/test_npu_ple_offload_e2e_a5.py`
>
> 目的：按开发回复（`ple.md`）补充 Qwen4 PLE 三个参数 `--ple-offload-embedding` / `--ple-offload-backend file` / `--ple-offload-dir` 的真实模型端到端用例。**A3 已通过，A5 在多种镜像/配置下均未能起服成功**，整理现象与日志请开发协助确认。

---

## 0. 结论摘要

- **A3（`cann9.2.0-a3-B091`）已完整跑通**：Qwen3.8-Flash-Next BF16 TP8，file backend，UVA 8/8，`ple_table_*.bin` 8 个共 95.37 GiB，`/server_info`、`/generate`、GSM8K 200 题 0.99、`npu graph: True` 全部通过。
- **A5 仍未跑通**：
  1. **B091 镜像**：decode graph capture 阶段失败（`Capture cuda graph failed`，device `wait timeout ... single notify wait` / `hccl other error`）；**关闭 PLE offload 后同样复现**，说明不是 3 个 PLE 参数引入；pyspy 显示卡在 Triton QSA `launch_graph_metadata` 编译并触发 soft watchdog。
  2. **B091 关闭 decode graph**：server 可启动，但首个 forward 在 vision `rot_pos_emb` 的 `rtMemcpyAsync` 报 `hccl other error` / stream 54 wait timeout。
  3. **B062 镜像（开发当时验证镜像）**：当前 `testcases-261230` 代码无法导入 `can_use_qsa_rmsnorm_mrope`（`ImportError`），B062 的 `sgl-kernel-npu` 过旧，不匹配当前代码。
  4. **最新镜像 `quay.io/ascend/sglang:cann9.2.0-950-20261228`**：
     - 默认 graph：权重加载、PLE mmap/UVA 8/8 均成功，进入 `Capture target decode NPU graph begin` 时**主机侧 OOM**（`aclrtMallocHostWithCfg error 207001` / `rtsMallocHost ... out of memory`，设备侧 avail mem≈90 GB）；此前 B091 的 HCCL/stream wait timeout 不再出现。
     - 关闭 decode graph：server 启动成功（`cuda_graph decode=0`），首个 `/health_generate` 503 后出现 `hccl other error` / `rtDeviceSynchronizeWithTimeout` / `PLE UVA cleanup failed`，进程 exit -9。
- 另外 A5 从 `/root/.cache/.cache`（NFS）读 335.3 GiB 权重非常不稳定：同一模型冷读曾耗时 1810s、3130s、7072s，甚至 7200s 超时（加载到 121/131 分片），影响迭代速度。

---

## 1. 测试配置与环境

### 1.1 公共配置（与 `ple.md` 开发实测配方一致）

- 模型：`Qwen/Qwen3.8-Flash-Next`（BF16，`Qwen4ExpForConditionalGeneration`，335.3 GiB），TP8。
- 启动参数（A5 额外 `--cuda-graph-max-bs-decode 4 --cuda-graph-bs-decode 2 4 --decode-log-interval 1`）：
  - `--trust-remote-code --attention-backend ascend --tp-size 8 --mamba-ssm-dtype bfloat16 --mem-fraction-static 0.85 --disable-radix-cache --random-seed 42 --max-running-requests 4 --max-total-tokens 8192 --max-mamba-cache-size 128 --chunked-prefill-size 8192 --max-prefill-tokens 8192`
  - PLE：`--ple-offload-embedding --ple-offload-backend file --ple-offload-dir <dir>`
- 环境变量：`HCCL_BUFFSIZE=200`、`OMP_NUM_THREADS=2`、`SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false`、`SGLANG_LOG_DECODE_GRAPH_KEY=1`。
- 诊断用开关：
  - 关闭 decode graph：`--cuda-graph-backend-decode disabled`
  - 关闭 PLE offload：去掉 `--ple-offload-*` 参数
  - 关闭 PLE 文件表 RSS trimmer：`SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB=0`

### 1.2 A5 runner 实际情况（诊断日志）

- runner label：`linux-amd64-a5-8`（8 卡，每卡 `avail mem≈122.5 GB`）。
- `/dev/shm`：**96 GiB**（`tmpfs size=100663296k`），容器 `--shm-size=160g` 未生效；PLE 表总大小 95.37 GiB，`_pick_ple_dir()` 阈值 120 GiB，因此 A5 实际把 PLE 目录落在 `/tmp`（overlay，约 2.5 TiB 可用），不是 tmpfs。
- `/root/.cache/modelscope`：**只读** NFS 挂载（25T，约 16T 可用），无法写入下载。
- `/root/.cache/.cache`：可写 NFS，测试自带的 ModelScope 下载能力已把模型落到 `/root/.cache/.cache/models/Qwen3.8-Flash-Next`（首次约 2h18m）。
- `ulimit -l unlimited` 在容器内无权限（`Operation not permitted`），memlock 保持 64 MB；但 A3 同样 64 MB 下 UVA 注册成功。

### 1.3 镜像

| 简称 | 镜像 | 结果 |
|---|---|---|
| B091 | `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B091` | graph 失败；关 PLE 同样失败；关 decode graph 首请求失败 |
| B062 | `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B062` | `ImportError: can_use_qsa_rmsnorm_mrope`（镜像过旧） |
| 20261228 | `quay.io/ascend/sglang:cann9.2.0-950-20261228` | graph 模式下 host OOM；关 decode graph 首请求 HCCL 失败 |

---

## 2. A3 通过记录（对照）

- Run：<https://github.com/Ascend/sglang/actions/runs/52292802041>
- Job：<https://github.com/Ascend/sglang/actions/runs/52292802041/job/161720234920>
- 镜像：`cann9.2.0-a3-B091`；runner：`linux-aarch64-a3-ascend-sglang-fed-8-runner-kdkpb`；commit `587a382d0e`
- 结果：
  - `Ran 2 tests in 4233.9s`，`Test Summary: 1/1 passed`
  - `/server_info`：`ple_offload_embedding=True`、`ple_offload_backend=file`、`ple_offload_dir` 与启动参数一致
  - 8/8 rank：`NPU PLE lookup route: uva (backend=file)`
  - `ple_table_*.bin`：8 个，总大小 `102400491520` bytes（95.37 GiB）
  - `/generate`：HTTP 200，输出以 `Paris.` 开头，`completion_tokens > 0`
  - GSM8K 200 题：`score=0.99`（阈值 0.94），decode 日志 `npu graph: True`
  - PLE 目录：`/dev/shm/ple-offload-e2e-dsxjbnjj`（A3 `/dev/shm` 128 GiB）

---

## 3. A5 全部尝试与详细链接

| # | 镜像 | 配置 | Run / Job | 关键结果 |
|---|---|---|---|---|
| 1 | B091 | 默认 graph + file（PLE 目录 `/tmp`） | [run 52291871032](https://github.com/Ascend/sglang/actions/runs/52291871032) / [job 161717497199](https://github.com/Ascend/sglang/actions/runs/52291871032/job/161717497199) | ❌ decode graph capture 34s 失败：`Capture cuda graph failed`，`wait timeout stream_id:56 single notify wait cntValue=0`，`hccl other error`；commit `aa4dba752b` |
| 2 | B091 | 关闭 PLE 文件表 RSS trimmer | [run 52306764859](https://github.com/Ascend/sglang/actions/runs/52306764859) / [job 161766994767](https://github.com/Ascend/sglang/actions/runs/52306764859/job/161766994767) | ❌ 同样在 graph capture 34s 失败；commit `61565bcc60` |
| 3 | B091 | 关闭 decode graph（PLE 保留） | [run 52353119023](https://github.com/Ascend/sglang/actions/runs/52353119023) / [job 161925644311](https://github.com/Ascend/sglang/actions/runs/52353119023/job/161925644311) | ❌ server 能启动（`cuda_graph decode=0`），首个 forward 在 `prepare_mm_inputs` → vision `rot_pos_emb` `.to(device)` 处 `rtMemcpyAsync ... hccl other error`，stream 54 wait timeout；commit `098613cb98` |
| 4 | B091 | **关闭 PLE offload**（诊断） | [run 52362645584](https://github.com/Ascend/sglang/actions/runs/52362645584) / [job 161958278064](https://github.com/Ascend/sglang/actions/runs/52362645584/job/161958278064) | ❌ 同样在 decode graph capture 失败；pyspy 显示卡在 Triton QSA `launch_graph_metadata` 编译（`triton _build_npu_ext` 子进程），`Scheduler watchdog timeout (300, soft=True)`，rank4 scheduler exit -6；commit `4b80608c80` |
| 5 | B062 | 默认 graph + file（开发当时镜像） | [run 52356872612](https://github.com/Ascend/sglang/actions/runs/52356872612) / [job 161938508150](https://github.com/Ascend/sglang/actions/runs/52356872612/job/161938508150) | ❌ `ImportError: cannot import name 'can_use_qsa_rmsnorm_mrope' from 'sgl_kernel_npu.operators.norm'`；commit `164ff79bd9` |
| 6 | 20261228 | 默认 graph + file（首次，timeout 7200s） | [run 52432822878](https://github.com/Ascend/sglang/actions/runs/52432822878) / [job 162196381462](https://github.com/Ascend/sglang/actions/runs/52432822878/job/162196381462) | ❌ NFS 冷读太慢，`popen_launch_server` 7200s 超时：`Multi-thread loading shards: 93% 122/131 [1:56:10]`；commit `7151d4e8ab` |
| 7 | 20261228 | 默认 graph + file（timeout 提升到 14400s） | [run 52448996977](https://github.com/Ascend/sglang/actions/runs/52448996977) / [job 162250222929](https://github.com/Ascend/sglang/actions/runs/52448996977/job/162250222929) | ❌ 权重加载成功（1810s），PLE mmap/UVA 8/8 成功；进入 `Capture target decode NPU graph begin` 立即 **host OOM**；commit `d00809c59a` |
| 8 | 20261228 | 关闭 decode graph（PLE 保留） | [run 52456470554](https://github.com/Ascend/sglang/actions/runs/52456470554) / [job 162274811365](https://github.com/Ascend/sglang/actions/runs/52456470554/job/162274811365) | ❌ 权重加载 7072s；server 启动成功（`cuda_graph decode=0`），首个 `/health_generate` 503 → `hccl other error` / `rtDeviceSynchronizeWithTimeout` / `PLE UVA cleanup failed`，exit -9；commit `9340d26866` |

---

## 4. 关键日志摘录

### 4.1 B091 默认 graph：decode graph capture 失败（job 161717497199 / 161766994767）

```text
Capture target decode NPU graph begin ...
...
aclnnSwiGlu failed, error code 507001
wait timeout occurred during task execution, stream_id:56, sq_id:7, task_pos:2, id:2,
timeout=1886s, subType=1(single notify wait), cntValue=0
...
_combine ... hccl other error
Exception: Capture cuda graph failed:
```

### 4.2 B091 关闭 PLE offload 仍失败（job 161958278064）

```text
Capture target decode NPU graph begin ...
Scheduler watchdog timeout (self.watchdog_timeout=300, self.soft=True)
... pyspy: TP5 卡在 launch_graph_metadata / _build_npu_ext (triton 编译子进程 Popen._communicate)
Rank 4 scheduler died during initialization (exit code: -6)
```

结论：B091 的 graph capture 失败**与 3 个 PLE 参数无关**，关闭 PLE 后仍复现。

### 4.3 B091 关闭 decode graph：首请求失败（job 161925644311）

```text
Engine startup timings ... cuda_graph={prefill=0.00, decode=0.00 ...}
GET /health_generate HTTP/1.1" 503 Service Unavailable
Traceback:
  ... prepare_mm_inputs -> get_embedding_and_mask -> qwen3_vl.py ... rot_pos_emb
  torch.cat(pos_ids).to(self.device, non_blocking=True)
EE9999 ... rtMemcpyAsync execution failed, reason=hccl other error
wait timeout ... stream_id:54 ... subType=1(single notify wait), cntValue=0
```

### 4.4 最新镜像 20261228：graph capture 主机侧 OOM（job 162250222929）

```text
Load weight end. elapsed=1811.09 s, type=Qwen4ExpForConditionalGeneration,
avail mem=91.79 GB, mem usage=30.69 GB.
Memory pool end. avail mem=90.73 GB
Capture target decode NPU graph begin. backend=full, num_tokens_per_req=1, avail mem=90.73 GB
torch.OutOfMemoryError: allocate_host_memory_slowpath:../torch_npu/csrc/core/npu/CachingHostAllocator.cpp:278
NPU function error: aclrtMallocHostWithCfg, error code is 207001
rtsMallocHost execution failed, reason=driver error:out of memory
```

说明：设备侧还有约 90 GB 可用，失败发生在 **host 侧内存分配**（`capture_decode_graph` 内）。同一次运行 PLE 已成功：

```text
NPU PLE lookup route: uva (backend=file)  # 8/8 rank
PLE table: file-backed mmap /tmp/ple-offload-e2e-itmars_v/ple_table_...bin (11.9 GiB)  # 8 个
```

### 4.5 最新镜像 20261228：关闭 decode graph 首请求 HCCL 失败（job 162274811365）

```text
Load weight end. elapsed=7072.40 s, ...
Memory pool end. avail mem=90.73 GB
Engine startup timings (s): load_weight=7072.40, kv_cache_allocation=0.72,
scheduler_e2e=7096.21, cuda_graph={prefill=0.00, decode=0.00, ...}
GET /health_generate HTTP/1.1" 503 Service Unavailable
EE9999 ... rtDeviceSynchronizeWithTimeout execution failed, reason=hccl other error
PLE UVA cleanup failed: npuSynchronizeDevice ... error code is 507001
Exception: Server process exited with code -9
```

---

## 5. 与开发回复 `ple.md` 的差异

`ple.md` 中开发确认**之前在 A3 和 A5 上都实际跑通过 Qwen4**（`Qwen3.8-Flash-Next` BF16，TP8）：

| 验证项 | A3 | A5 |
|---|---|---|
| Pinned 起服务 | 通过 | 通过 |
| File 起服务 | 通过 | 通过 |
| 指定 PLE 目录 | 通过 | 通过 |
| UVA 映射 | 8/8 rank | 8/8 rank |
| File 表文件 | 8 个，约 95.4 GiB | 8 个，约 95.4 GiB |
| 实际生成请求 | 通过 | 通过 |
| NPU 图回放 | 通过 | 通过 |

A5 上 pinned 和 file 对同一请求的 32 个 token ID 完全一致。

但需要注意，开发验证使用的环境与当前 CI 不一致：

| 环境 | 开发 A3 | 开发 A5 | 当前 CI A3 | 当前 CI A5 |
|---|---|---|---|---|
| 镜像 | `main-cann9.1.0-a3`（另加容器内动态 prefill 算子补丁） | `cann9.2.0-950-B062` | `cann9.2.0-a3-B091` | `cann9.2.0-950-B091` / `quay...:cann9.2.0-950-20261228` |
| SGLang commit | `8bddbb0b28` | `3810e97555` | 最新 `testcases-261230` | 最新 `testcases-261230` |
| sgl-kernel-npu | 2026.11.0.post4 | 2026.11.0.post4 | B091 内置版本 | B091 / 20261228 内置版本 |

`ple.md` 第 ③ 节也明确写了：**“B091 镜像上的 Qwen4 完整起服需要实际验证。”** 当前 A5 失败正好落在该未验证组合上。

---

## 6. 想请开发协助确认的问题

1. **A5 最新代码 + 新镜像的匹配关系**：当前 `testcases-261230` 代码（含 Qwen4 PLE 适配）在 A5 上验证过的最新镜像/`sgl-kernel-npu` 组合是哪个？B062 因缺少 `can_use_qsa_rmsnorm_mrope` 已无法运行当前代码，B091 和 `quay.io/ascend/sglang:cann9.2.0-950-20261228` 分别出现 graph capture HCCL 失败与 host OOM。
2. **20261228 镜像 graph capture 的 host OOM**：`Capture target decode NPU graph begin` 时 `aclrtMallocHostWithCfg` 报 207001 / `rtsMallocHost out of memory`，而设备侧 avail mem≈90 GB。是否与 A5 runner 主机内存/cgroup 限制、PLE 表 mmap 在 overlay `/tmp`（95.37 GiB）占用 host page cache，或 graph capture 需要的主机侧 pinned buffer 有关？是否建议改用 tmpfs（A5 `/dev/shm` 仅 96 GiB，表 95.37 GiB 余量很小）或减少 graph capture 的 host 内存？
3. **A5 关闭 decode graph 的首请求 HCCL 失败**：B091 与 20261228 均在首个 `/health_generate` 出现 `rtMemcpyAsync/rtDeviceSynchronizeWithTimeout ... hccl other error`（A3 相同代码/配置正常）。是否与 A5 的 `HCCL_BUFFSIZE=200`、8 卡 HCCL 配置、或关闭 graph 后首请求路径有关？需要哪些环境变量/参数调整？
4. **B091 关闭 PLE 仍复现 graph capture 失败**：pyspy 显示卡在 Triton QSA `launch_graph_metadata` 编译并触发 watchdog，是否 B091 A5 镜像本身对 Qwen4 QSA 图捕获支持不完整，需要特定镜像或补丁？
5. 如果方便，请提供一个在 A5 上能稳定起服的镜像 tag + 启动参数/环境变量清单，我们可以在 CI 上按该组合重新验证 PLE 3 参数端到端用例。

---

## 7. 复现入口

- PR（含两个新增测试文件与临时 CI workflow）：<https://github.com/Ascend/sglang/pull/1622>
- 测试文件：
  - `test/registered/npu/basic_function/offloading/test_npu_ple_offload_e2e_a3.py`
  - `test/registered/npu/basic_function/offloading/test_npu_ple_offload_e2e_a5.py`
- A3 成功用例：<https://github.com/Ascend/sglang/actions/runs/52292802041/job/161720234920>
- A5 最新镜像两次关键失败：
  - graph capture host OOM：<https://github.com/Ascend/sglang/actions/runs/52448996977/job/162250222929>
  - 关闭 decode graph 首请求 HCCL 失败：<https://github.com/Ascend/sglang/actions/runs/52456470554/job/162274811365>
- A5 B091 关闭 PLE 复现（排除 PLE 参数因素）：<https://github.com/Ascend/sglang/actions/runs/52362645584/job/161958278064>
- 模型下载 PR（sync-tools）：<https://github.com/ascend-gha-runners/sync-tools/pull/248>（已解决冲突，待加 `model-download` label；测试内自带下载能力已在 A3/A5 验证可用，A5 模型落盘在 `/root/.cache/.cache/models/Qwen3.8-Flash-Next`）
