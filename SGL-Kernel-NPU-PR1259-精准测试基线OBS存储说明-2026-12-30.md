# 精准测试 P0：为什么需要 OBS，以及那两个 secret 到底是什么

> 面向：maintainer / 评审同学
> 相关 PR：`sgl-project/sgl-kernel-npu` #1259（`ci(precision): add kernel coverage baseline workflow`）
> 日期：2026-12-30

---

## 0. TL;DR

精准测试需要**一个能跨 workflow run 存活、可稳定寻址的基线存放处**：基线每天在 `main` 上产出一次（就是 #1259），但之后要被**另一次 run、另一个 workflow**（P1 的 PR 侧推荐 job，最终 P2 的门禁）读取。GitHub Actions artifact 做不到这件事（绑定 run、会过期、名字里带 `run_id`/`attempt`，PR run 无法可靠寻址"昨天 main 的基线"），所以需要一个对象存储桶。我们复用已有的 `sglang-npu` 桶，路径 `obs://sglang-npu/kernel/coverage/{cann}/{chip}`，用 obsutil 上传。

那两个 secret 就是**一对华为云 OBS 访问密钥**：`OBS_ACCESS_KEY_PRECISION` = Access Key ID（身份），`OBS_SECRET_ACCESS_KEY_PRECISION` = Secret Access Key（签名密钥，等同密码）。它们只需要对 `sglang-npu/kernel/coverage/**` 有写权限。在 workflow 里它们只决定**一个 step** 是否执行：两个都存在 → 每天（schedule）或手动 `upload_obs` 时上传基线；不存在 → 打一条 notice，只产出 7 天 artifact，**不会 fail**，而且 **PR run 永远不发布**。

它**不是合入阻塞项**：secrets 是运行时读取的，先合入、后配凭据不需要改任何代码。但 P0 的定义就是"每天产出并**发布**基线"，不配的话基线只存在于会过期的 artifact 里，P1 的推荐 job 就没有稳定可下载的基线，精准测试会停在 P0。

---

## 1. 术语：P0 / P1 / P2 / P3 分别是什么

精准测试按"先观察、再动手"分四个阶段推进，编号是**阶段序号**（不是优先级）：

| 阶段 | 名称 | 做什么 | 门禁行为 | 状态 |
| --- | --- | --- | --- | --- |
| **P0** | 每日基线 | 每天在 `main` 上全量采集覆盖率，产出"用例 → 覆盖了哪些产品代码行/函数"的映射表 `test_case_map.json`，校验通过后发布到 OBS | 不变 | **本 PR（#1259）做的就是这一段** |
| **P1** | PR 推荐（灰度） | 每个 PR 用"diff + 基线"算出一份推荐用例清单和报告，只产出报告/artifact，供与开发对齐"该跑哪些用例" | **不变（仍跑全量）** | #1259 合入后新开 PR |
| **P2** | 精准执行 | 打开开关后，门禁只跑推荐清单里的用例 | 只跑推荐 | 待 P1 稳定、漏报可接受 |
| **P3** | 回放对齐 | 每天回放最近 N 个已合入 PR，输出"推荐 vs 实际"，驱动规则迭代 | — | 长期 |

一句话：**P0 造数据 → P1 只看不动 → P2 才真正省时间 → P3 持续校准**。本文要解释的 OBS，就是 P0 产出、P1/P2 消费的那个"基线存放处"。

## 2. 精准测试的数据流：为什么必须有一个"共享的基线存放处"

```
[P0 每日基线]  main 上每天全量采集覆盖率 → 建 map → 校验（fail-closed）→ 发布到 OBS
                                    │
                                    │  跨 run / 跨时间读取（PR 侧只读，不写）
                                    ▼
[P1 PR 推荐]   PR diff + 基线 → 插件推荐用例 → 分桶 → 报告 / artifact（门禁不变）
                                    ▼
[P2 精准执行]  门禁只跑推荐清单
```

关键点：**生产者与消费者不是同一次 run**。

| 角色 | 什么时候跑 | 在哪跑 | 需要什么 |
| --- | --- | --- | --- |
| 生产者（P0，#1259） | 每天 UTC 20:00 | `main` | 把 `coverage.tar.gz` + `test_case_map.json` 放到一个**稳定路径** |
| 消费者（P1，后续 PR） | 每个 PR | PR 的 merge ref | 读**昨天 main 的**那份基线 |

### 为什么 GitHub Actions artifact 不够

1. **绑定 run**：artifact 属于某一次 run，名字里带 `run_id` 和 `attempt`（`kernel-coverage-{cann}-{chip}-{run_id}-{attempt}`），没有"永远指向最新基线"的稳定地址。
2. **会过期**：我们显式设了 7 天保留；P1 需要的是"每天都有、随时可读"的基线。
3. **跨 run / 跨 workflow 读取很别扭**：要靠 API 遍历 run 列表、挑出最新一次成功的、再按名字匹配，逻辑脆弱且要额外权限。
4. **fork PR 场景**：PR run 用的是 base 仓库的 token，跨仓库 artifact 不可读。
5. **插件的 `download-coverage` 期望的是桶 + 固定前缀**，不是 run 相关的 artifact 名。

### 为什么不用其他方案

| 方案 | 不用的原因 |
| --- | --- |
| 提交到 git 分支 / release | 体积可观（covdata + 源码快照 `covstub/`），污染历史，权限模型不匹配 |
| 放某台内网机器 | workflow 跑在自托管 runner 上，没有稳定可访问的共享存储 |
| 插件自带的 OIDC 下载 | 插件 `download-coverage` 依赖 OIDC，与我们选的"obsutil + 静态 AK/SK"方案不兼容 |
| **对象存储（本方案）** | 稳定路径、可设生命周期、仓库已在用（#1341 发第三方包、DeepEP 产物） |

---

## 3. OBS 是什么（最小必要概念）

- **桶（bucket）**：命名空间，我们用 `sglang-npu`（复用，不新建）。
- **对象 key**：桶内的路径，我们用 `kernel/coverage/{cann}/{chip}/`，所以四条腿各占一个目录：
  - `obs://sglang-npu/kernel/coverage/9.2.0/a3/`
  - `obs://sglang-npu/kernel/coverage/9.2.0/a5/`
  - `obs://sglang-npu/kernel/coverage/9.3.0/a3/`
  - `obs://sglang-npu/kernel/coverage/9.3.0/a5/`
- **endpoint**：区域接入点，`obs.cn-southwest-2.myhuaweicloud.com`（西南-贵阳）。
- **认证**：AK/SK 签名（这就是那两个 secret）。
- **ACL**：对象是否公开读；我们上传时加 `-acl=public-read`，让 P1 下载基线不必再发凭据。

---

## 4. 那两个 secret 是什么、在 workflow 里怎么被用

| secret 名 | 是什么 | 需要的权限 |
| --- | --- | --- |
| `OBS_ACCESS_KEY_PRECISION` | 华为云 OBS **Access Key ID**（身份标识） | 对 `sglang-npu/kernel/coverage/**` 的写权限（`PutObject`；若要 `obsutil ls` 自检还需要 `ListBucket`） |
| `OBS_SECRET_ACCESS_KEY_PRECISION` | 华为云 OBS **Secret Access Key**（签名密钥，等同密码，**不可泄露**） | 同上 |

workflow 里的实际用法（[kernel-coverage-baseline.yml](https://github.com/sgl-project/sgl-kernel-npu/blob/ci/kernel-coverage-baseline/.github/workflows/kernel-coverage-baseline.yml)）：

1. **`obs` 门控 step**：两个 secret 都非空 → `enabled=true`；否则输出 `::notice::OBS_ACCESS_KEY_PRECISION / OBS_SECRET_ACCESS_KEY_PRECISION are not configured; this run only produces Actions artifacts` 并继续。
2. **`Publish baseline to OBS` step**：
   - 条件：`enabled == 'true' && (github.event_name == 'schedule' || inputs.upload_obs)` → **PR run 永不发布**；
   - 若 runner 上没有 obsutil，自动下载对应架构的二进制；
   - `obsutil config -i=$OBS_ACCESS_KEY_ID -k=$OBS_SECRET_ACCESS_KEY -e=$OBS_ENDPOINT`；
   - `obsutil cp coverage.tar.gz $OBS_DEST/ -f -acl=public-read` 与 `obsutil cp coverage-out/test_case_map.json $OBS_DEST/ -f -acl=public-read`；
   - 上传失败 → step 失败 → **本次不发布**（fail-closed，保留上一版基线）。
3. **artifact**：无论有没有 secrets，始终上传 7 天 artifact 便于排查。

---

## 5. 为什么是"这两个"名字，和 #1341 的 key 有什么区别

| | #1341（第三方包发布） | 精准测试基线（#1259） |
| --- | --- | --- |
| secrets | `OBS_THIRD_PARTY_ACCESS_KEY_ID` / `OBS_THIRD_PARTY_SECRET_ACCESS_KEY` | `OBS_ACCESS_KEY_PRECISION` / `OBS_SECRET_ACCESS_KEY_PRECISION` |
| 桶 | `sglang` | `sglang-npu` |
| 路径 | `sgl-kernel-npu/` | `kernel/coverage/{cann}/{chip}/` |
| 上传方式 | `python .github/scripts/third_party_obs_upload.py third_party_binaries` | `obsutil cp` |
| 用途 | 发布第三方算子二进制包 | 发布覆盖率基线（map + covdata） |

**不是同一套**。即使技术上能复用，也建议分开：

- **最小权限**：基线只需要写一个前缀，不该拿到"发布第三方包"的权限；
- **职责分离**：覆盖率基线与算子包发布的故障/轮换互不影响；
- **可吊销**：出问题只吊销一把 key。

> 如果 maintainer 明确说"就用现成那把 key"：只要它的策略覆盖 `sglang-npu/kernel/coverage/**`，我们把 workflow 里 obsutil 那步的凭据来源换成对应 secret 名即可（**一行 env 映射**），不需要新建 secret。

---

## 6. 为什么 PR #1259 现在就需要（而不是等 P1）

- **P0 的定义就是"每天产出并发布基线"**，发布链路（含 fail-closed 校验、obsutil 上传、secrets 缺失退化）已经在 #1259 里写完并验证过；缺的只是凭据。
- **不配的后果**：基线只在 Actions artifact 里（7 天过期），P1 的 recommend job 没有稳定可下载的基线 → 精准测试停在 P0，无法进入 P1 灰度。
- **不阻塞合入**：secrets 是运行时读取的，先合入、后配凭据，**不需要改任何代码**。
- **早配的好处**：可以立刻手动跑一次 `workflow_dispatch` + `upload_obs=true` 验证整条上传链路，而不是等到 P1 才第一次真正写 OBS。

---

## 7. 安全说明（如实版）

**上传内容**（每条腿一个目录）：

| 对象 | 内容 | 敏感度 |
| --- | --- | --- |
| `coverage.tar.gz` | `coverage-out/`（每个用例的 covdata、`run_log.json`、合并后的 `.coverage`）+ `covstub/`（仓库 Python 源码的一份快照，用于让插件解析源文件） | 无凭据；含仓库源码副本 |
| `test_case_map.json` | 用例 → 覆盖的文件 / 行号 / 函数 | 无凭据 |
| `collection_report.json`、`coverage.xml` | 采集统计与覆盖率报告 | 无凭据 |

- **不含**任何 token / AK/SK / 测试数据 / 模型权重。
- `covstub/` 是仓库源码副本，但上游 `sgl-project/sgl-kernel-npu` 本身是 **public**，所以 `-acl=public-read` 不构成额外泄露；**如果将来仓库转私有，需要把 ACL 改成私有并给 P1 配读凭据**。
- AK/SK 只存在仓库 secrets；workflow 通过环境变量传给 obsutil，GitHub 会自动 mask，不会打印到日志。
- **轮换**：随时在华为云吊销并重建 key，更新 secret 即可，无需改代码。

---

## 8. maintainer 需要做什么

**步骤**（GitHub 侧约 1 分钟）：`Settings → Secrets and variables → Actions → New repository secret`

| 名字 | 值 |
| --- | --- |
| `OBS_ACCESS_KEY_PRECISION` | 华为云 OBS Access Key ID |
| `OBS_SECRET_ACCESS_KEY_PRECISION` | 华为云 OBS Secret Access Key |

- 只需要对 `obs://sglang-npu/kernel/coverage/**` 有写权限；**已有 key 覆盖该前缀可直接复用**，不必新建 IAM 用户。
- 可选（同一页 Variables 标签页）：`PRECISION_MIN_CASES`（默认 200）、`PRECISION_MAX_EMPTY_CASES`（默认 25），不配就走默认值。

**验证**：手动运行 `Kernel Coverage Baseline` 并勾 `upload_obs`，`Publish baseline to OBS` 会把两个对象传到 `obs://sglang-npu/kernel/coverage/{cann}/{chip}`。

**回滚**：删掉这两个 secrets 即可，workflow 自动退回"只出 artifact"，不会 fail。

---

## 9. FAQ

**Q：能不能复用 #1341 的 key？**
A：只有当那把 key 的 IAM 策略同时允许写 `sglang-npu/kernel/coverage/**` 才行（它当前写的是 `sglang` / `sgl-kernel-npu/`）。技术上可行，但建议分开（最小权限、职责分离）。若确认复用，我们改一行 env 映射。

**Q：为什么不新建桶？**
A：复用已有桶、只加一个前缀，避免新增资源与审批；路径按 `{cann}/{chip}` 分层，跨环境漂移实测（a3 vs a5 有 239/250 个用例覆盖不同；CANN 9.3.0 在 a5 上会丢掉 `_third_party/sgl_ops_transformer_dsv4` 覆盖）要求基线必须分开存。

**Q：会不会占很多空间 / 很贵？**
A：每天 4 个目录、每目录 2 个对象；可以给 `kernel/coverage/` 前缀配 OBS 生命周期规则（比如只保留最近 N 天），成本可忽略。

**Q：为什么不用 OIDC？**
A：插件的 `download-coverage` 依赖 OIDC，与"obsutil + 静态 AK/SK"方案不兼容；且 P1 的下载路径我们统一用 obsutil 读同一前缀。

**Q：为什么 PR run 不发布？**
A：PR run 只做采集与建图校验，避免任何 PR 往基线目录写东西；发布只在 `schedule` 或手动 `upload_obs` 时发生。
