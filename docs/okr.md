# superinfer OKR

最后更新：2026-10-25，开机就绪轮（`docs/brief-boot.md`）。状态列按 V1–V4 实测改写（`docs/verify/V1.md`…`V4.md`），
本轮修掉的缺陷标了修复 commit；开机判定见 `docs/readiness-to-boot.md`。
每个任务项有一行状态、一行证据。证据是 commit 短哈希，或一条可重跑的命令。
状态只有三种：**完成**、**部分**、**未开始**。

---

## O0 总目标

在 H200（SM90）上用 superinfer 服务 DeepSeek-V4.1-Flash 与 GLM-5.3-Flash：先跑通，再谈性能。
Kimi-K3 延后，不占当前范围。

判定标准，四条全中才算达标：

1. `scripts/gate.sh` 绿。
2. 8 条路由对真实引擎应答，且 probe 无 `unsupported`。
3. 同一超参下，服务路径与 `examples/offline_inference.py` 逐 token 一致。
4. p95 token 间隔有基线数字，能对比 MPK。

---

## O1 服务层：不依赖 GPU 就能跑通全套 API

| 任务项 | 状态 | 证据 |
|---|---|---|
| 8 条路由的契约与 openapi | 完成 | `caf3469`；V1 判部分（`/server_info` 多出未声明字段、生成路由空 schema），本轮 `79511f0` 修复，served `/openapi.json` 与 yaml 由 `tests/server/http/test_openapi_served.py` 逐路由比对 |
| 服务骨架 + 119 个分组占位 | 完成 | `2298a13` `3d6f1c4` |
| A 组：协议转换、原生路由、OpenAI 两路由 | 完成 | `4dbc4c2` `659f98f` `4301174` `af44b3a` |
| B 组：三分词器模板、推理/工具解析、增量解码 | 完成 | `eafda40` `735d44a` `c5c5b1c` `7fed004` |
| D 组：四种调度策略、前缀索引、统一池与 PD 池路由 | 完成 | `2c3cda8` `aeb5b5f` `10181d1` |
| F 组：回环 KV 传输、PD 编排 | 完成 | `5ec8fd5` `e056b2e` |
| 集成修复：26 红 → 0，连跑三次 | 完成 | `936eb72` `b52fb72` |
| 结构化请求日志（0 行 → 生命周期 + 阶段计时 + 关联 id） | 部分 | `efc456c`；V3：阶段计时恒为 null。`6456bb2` 填上 queue/prefill/max batch；`handoff_ms` 仍需 seam 改动（CHANGE-REQUESTS BOOT-V3） |
| 请求体严格校验、拒绝 `n>1`、服务端 stop_token_ids | 完成 | `af44b3a` `7fed004` |

判定命令：`scripts/gate.sh`。V1 实测时为 724 passed / 72 skipped（855 是旧报告数字，不再引用）；本轮末见 `docs/readiness-to-boot.md`。

---

## O2 三个模型：认得出来、规划得出、跑得起来

| 任务项 | 状态 | 证据 / 缺口 |
|---|---|---|
| 家族识别（三个 architectures 字面量） | 完成 | `07c8c3b` |
| GLM-5.3-Flash 层规划 45 = 34 KDA + 11 稀疏 MLA | 完成 | `52eb456` |
| Kimi-K3 层规划 93 = 69 KDA + 24 MLA + 1 dense | 完成 | `52eb456` |
| GLM-5.3-Flash 运行时（权重、KDA、mHC、采样） | 未开始 | 缺口 1500–3500 行，属 engine；runtime factory 仍是 `superinfer/models/ports/worker.py:8` 的 TODO（V2）。dry-run：精度 FP8 128×128 原生可用，EP8 下 54.5 GB 权重 + 33.3 GB KV/state，放得下 |
| Kimi-K3 运行时 | 未开始 | 老板决定延后。dry-run 新发现：非专家 BF16 权重每个 DP rank 一份约 114 GB，EP64 时单卡权重仍 136.97 GB > 119.85 GB，**此引擎布局下 H200 放不下**，需要 TP 或非专家权重 FP8 |
| V4.1 统一服务（真引擎 + 8 路由） | 部分 | `23b79b6`，代码在，H200 未验。真实 checkpoint（`engram_layer_ids=[1,14]`）在 SM90 曾被精度层整体拒绝，`b196f3a` 修复；`--dry-run --ep 8`：权重 81.96 GB/卡 + KV 2.69 GB，预算 119.85 GB |

---

## O3 H200 内核：一张表、能选、能探、能验

| 任务项 | 状态 | 证据 / 缺口 |
|---|---|---|
| 单一 kernel 数据源 `deepinfer/kernels.toml` | 部分 | `907fae9` `785af61`；V2：机制完成，表内 research TODO 未实测 |
| probe 与表逐行对齐的漂移测试；`python -m superinfer.kernels.probe --summary` 输出 `58 kernel rows + 83 role rows`（kernel rows 含 MPK 1 行） | 部分 | `b8acc0b`；CPU 上 kernel rows 全 `no_device`；`tests/server/kernels/test_probe.py::test_docs_quote_the_probe_summary` 在文档数字与 probe 不符时失败。上机门：`scripts/probe_gate.py`（`c71b80d`） |
| 文档由同一份表渲染 | 完成 | `907fae9` |
| SM90 精度转换：FP4 专家 → FP8，scale 用 FP32 [128,128] | 部分 | `cfc87ed`；V2：代码在，张量测试在无 torch 环境跳过。Engram 表的 SM90 转换（UE8M0/32 → FP32/128）本轮 `b196f3a` 补上，CPU torch 测试最大相对误差 4.07e-6（相对块最大值） |
| SM90 indexer：FP4 → FP8 非 MX | 部分 | `cfc87ed`；V2：选择与算子在，H200 未验（M3） |
| 架构选择器收口，`PLATFORM.is_gpu` 决策归零 | 部分 | `cfc87ed`；V2：grep 归零，但 `platform.py` 基类仍有 3 个空/抛异常体，H200 未执行 |
| V4.1 稀疏解码的 SM90 原生核 | 未开始 | FlashMLA 只有 SM100；现在靠 `torch_sparse_attention` 兜底 |
| H200 上定矩阵（把 TODO 变实测） | 未开始 | 需 H200，`probe` 现在全 `no_device` |

判定命令：`python -m superinfer.kernels.probe`，58 kernel rows 全部 `ok` 或 `unsupported_arch` 有据；开机前置门是 `scripts/probe_gate.py --model <V4.1> --ep 8` 为 PASS。

---

## O4 可运维：日志、PD、故障面

| 任务项 | 状态 | 证据 / 缺口 |
|---|---|---|
| 结构化日志与关联 id | 完成 | `efc456c` |
| PD 房间租约、过期、崩溃回收 | 完成 | `2146716` |
| KV 布局指纹，先比指纹再搬字节 | 完成 | `2146716` |
| 三个失败用例：半途中断、decode 进程死、版本偏斜 | 完成 | `2146716` |
| 能力自述：不支持 PD 的实例要自报 | 完成 | `2146716`；`disagg`/`disagg_reason` 本轮进入 openapi 契约（`79511f0`） |
| 跨进程 / 跨节点 KV 传输 | 未开始 | 阻塞于原生 block table 与首 token 元数据（C-2）与 D-1；`_make_native_engine` 在 `deepinfer_adapter.py` 明确拒绝 PD（V3）。原生 `_export()` 缺指纹的潜在缺陷已修（`6456bb2`） |
| 前缀复用（跨请求保留 KV 块） | 未开始 | 阻塞于 C-1，当前如实报「零命中」；`_make_native_engine` 明确拒绝（V3） |

---

## O5 架构正交：三个轴，一份数据

| 任务项 | 状态 | 证据 |
|---|---|---|
| 三轴设计与交叉表冻结 | 完成 | `f101439` `docs/ortho.md` |
| ORT-A：`Precision` / `KernelSet` / `CacheFormat` 值对象 | 完成 | `63a8f01` `d777f8b`；V4 复现 `PlatformFacts.has()` 对自定义表误报 Unknown capability，`b194c8c` 修复并加测试 |
| ORT-B：表驱动解析 + 渲染 + 漂移测试 | 完成 | `785af61` `5a75413` |
| ORT-C：11 个 deepinfer 调用点迁移到三轴 | 部分 | `f8c6b31` 已合并；V4：迁移完成，H200 未执行，宽口径零桩不成立 |
| 轴隔离测试（改一个轴，另两个输出不变） | 完成 | `0ccce10` |

判定：`grep -rn "PLATFORM.is_gpu" deepinfer/model_executor/models/v4_modules/` 返回 0。

---

## O6 MPK：研究候选，不算交付

| 任务项 | 状态 | 证据 / 缺口 |
|---|---|---|
| MPKEngine 走后端契约，CPU 全绿 | 部分 | `9de6d06`；V4：只有注入假后端时可用，`superinfer/engine/mpk.py` `_create_backend` 无条件抛错，正常启动 STARTING→FAILED |
| 深度审计：真实调用面、上游 API 对位 | 完成 | `68114ef` |
| 真实 Mirage 设备后端 | 未开始 | 缺口 400–800 行 |
| 目标模型 builder（V4.1 / GLM-5.3） | 未开始 | 上游没有，缺口 2000–5000 行/模型 |
| Hopper 上的 MLA / KDA / FP8 MoE 任务路径 | 未开始 | 缺口 4000–10000 行 |
| Qwen3 便宜路线（先证明 MPK 到底快不快） | 未开始 | 2300–5450 行 + 1 GPU-小时 |

结论句：MPK 现在 7 个方法里 6 个是 host 逻辑，Mirage 调用 0 次。目标模型差 9000–22000 行。

---

## O7 上机验证：每一项写清「需要什么才能验」

| 任务项 | 状态 | 需要什么 | 本地能先做什么 |
|---|---|---|---|
| 8×H200 单节点开机 | 未开始 | 8×H200（141 GB/卡），单节点 NVLink | 无 |
| 基线一：同 superinfer `--engine deepinfer` | 未开始 | 上述 8 卡 + V4.1-Flash 权重 | stub 引擎下 8 条路由已全量黑盒通过 |
| 基线二：`examples/offline_inference.py` | 未开始 | 同上 | 无 |
| 外部对照：vLLM / SGLang H200 recipe | 未开始 | 同上（独立环境） | 无 |
| M1 GEMM 形状与精度 | 未开始 | 1×H200，15 GPU-分钟 | `python -m superinfer.bench kernels m1 --device cpu`：PASS，kernel_rms_rel_err 0.00167 ≤ 1e-2（`529b0eb`） |
| M2 attention 链 | 未开始 | 1×H200 + V4.1 头数/维度，20 GPU-分钟 | `bench kernels m2 --device cpu`：PASS，max_abs_err 9.8e-4 |
| M3 indexer 精度与质量 | 未开始 | 核隔离 1×H200 10 GPU-分钟（本次开机）；整模质量 8×H200 120 GPU-分钟（第二次开机） | `bench kernels m3 --device cpu`：PASS，合成数据 top-k 重合 0.967 |
| M7 low-M GEMM 与页大小 | 未开始 | 1×H200，10 GPU-分钟 | `bench kernels m7 --device cpu`：PASS，rms_rel_err 0.00169 |

固定负载：1 请求、batch=1、输入 2048、输出 256、greedy，关前缀复用和投机。
每条只记四个数：TTFT、p50 间隔、p95 间隔、accepted tok/s。一条命令：`python -m superinfer.bench serve --url URL --runs 5 --warmup 1`。
上机顺序、每步判据、GPU-分钟与回滚：`docs/boot-plan.md`（合计 175 GPU-分钟）。

## O8 硬件门槛清单：每一行缺什么

本表回答「为什么现在不能给数字」，不是「不能验证」。每行都写明需要什么资源才能验完。

| 能力 | 当前状态 | 验证所需资源 | 能不能在本机先验一部分 |
|---|---|---|---|
| V4.1 稀疏解码的 SM90 原生核 | 兜底 `torch_sparse_attention` | 1×H200 + FlashMLA hopper 分支（`ba89a34` 谱系）编译成功 | 能：兜底路径的数值正确性（V5，SM89） |
| H200 上 kernel 矩阵定稿（19 个 TODO） | 表已冻结，值未实测 | 1×H200，`probe` 一轮 | 能：probe 在 SM89 上跑，验证门是真的会拒（V5） |
| GLM-5.3-Flash 运行时 | 只有层规划 | 8×H200 + GLM-5.3-Flash 权重（321B 总/18B 激活，约 328 GB fp8） | 能：家族识别与层规划（已完成） |
| Kimi-K3 运行时 | 老板决定延后 | 16×H200 两节点 + 1.48 TB MXFP4 权重，且非专家权重需 TP 或 FP8（dry-run：EP64 单卡仍 136.97 GB） | 能：层规划、dry-run 显存估算（已完成） |
| 跨进程/跨节点 PD | 同进程回环 | 2 台各 8×H200 + NVLink 或 RDMA，加原生 block table 桥 | 能：房间状态机与失败路径（已完成） |
| 前缀复用 | 如实报零命中 | 原生 block table / checkpoint 接口 | 能：索引与指纹逻辑（已完成） |
| MPK 真实性能 | 后端为空（`_create_backend` 无条件抛错，V4） | 1×H200 + Mirage `mpk` 分支编译；先用 Qwen3 验证收益 | 能：生命周期与取消语义（已完成） |
| 两批重叠（TBO） | 未实现 | 8×H200 + 暴露的 EP 通信时间线 | 无 |

判据不变：p95 token 间隔比值 ≤0.80 且输出逐 token 一致，才算 MPK 有价值。

---

## 29 个计划任务 × commit

| 任务 | 内容 | 状态 | commit |
|---|---|---|---|
| T-A1 | 引擎一致性套件 | 完成 | `4dbc4c2` |
| T-A2 | 原生协议转换 | 完成 | `659f98f` |
| T-A3 | `/generate` `abort` `flush` | 完成 | `4301174` |
| T-A4 | 引擎 seam 导入守卫 | 完成 | `e11004c` |
| T-A5 | OpenAI 两条路由 | 完成 | `af44b3a` |
| T-B1 | 增量解码 + stop 串 | 完成 | `eafda40` |
| T-B2 | 分词器 + V4.1 模板 | 完成 | `735d44a` |
| T-B3 | GLM / K3 模板 | 完成 | `735d44a` |
| T-B4 | 推理 / 工具解析 | 完成 | `c5c5b1c` |
| T-B5 | TokenizerManager | 完成 | `7fed004` |
| T-C1 | 采样与输出转换 | 完成 | `23b79b6` |
| T-C2 | IPC + 假 worker 环路 | 完成 | `23b79b6` |
| T-C3 | V4.1 统一服务 | 部分 | `23b79b6`（未上机） |
| T-C4 | 前缀复用接线 | 未开始 | 阻塞 C-1 |
| T-C5 | PD 角色 hook | 部分 | `23b79b6`（真传输阻塞 C-2） |
| T-D1 | 四种调度策略 | 完成 | `2c3cda8` |
| T-D2 | 前缀索引 | 完成 | `aeb5b5f` |
| T-D3 | 统一池路由 | 完成 | `10181d1` |
| T-D4 | PD 池路由 | 完成 | `10181d1` |
| T-E1 | 家族识别 | 完成 | `07c8c3b` |
| T-E2 | GLM 移植 | 部分 | `52eb456`（层规划完成，运行时空） |
| T-E3 | K3 移植 | 部分 | `52eb456`（同上，老板决定延后） |
| T-F1 | 回环 KV 传输 | 完成 | `5ec8fd5` |
| T-F2 | PD 编排 | 完成 | `e056b2e` |
| T-F3 | RDMA 后端 | 未开始 | 阻塞 D-1 |
| T-F4 | 两节点 PD | 未开始 | 等 C-2 |
| T-G1 | 探针与矩阵一致 | 完成 | `b8acc0b` |
| T-G2 | H200 上定矩阵 | 未开始 | 需 H200 |
| T-G3 | MPK 引擎（契约级） | 完成 | `9de6d06` |

计数：完成 21，部分 4，未开始 4。合计 29。

---

## 未解决的决定

| 编号 | 内容 | 影响 |
|---|---|---|
| D-1 | KV 传输后端 Mooncake 还是 NIXL | 决定 T-F3 怎么写 |
| D-12 | Kimi-K3 上不上 16×H200 | 已被「延后」覆盖 |
| D-15 | Hopper 上 KV 用 BF16 还是 FP8 | 影响精度与显存，需上机测 |
| D-18 | V4.1 的 FP4 权重走哪条 dequant 路线 | 影响吞吐上限，需上机测 |
| D-19 | `deepinfer/` 允许的白名单改动 | 已定：16 个文件，+577/-58 |

---

## 这份文档怎么维护

1. 只有本文件是汇总层，明细都在 `docs/`、`docs/reports/`、`docs/reviews/`。
2. 每个任务项的 commit 是真哈希，用 `git log --oneline` 可查。
3. 状态变化只改本文件，不改历史提交。
4. 上机之后，O3 的「H200 上定矩阵」与 O7 全部条目要回填实测数字。

---

## Scope change 2026-10-25 — V4.1 only, GLM shelved

Owner's decision: 「V4.1 做好 GLM 搁置」. Kimi-K3 stays deferred as decided earlier.

What this changes:

| Area | Before | Now |
|---|---|---|
| Active model families | DeepSeek-V4.1, GLM-5.3, (Kimi-K3 deferred) | **DeepSeek-V4.1 only** |
| Kernel roles that must close | 39 roles in `deepinfer/kernels.toml` across three families | **10 roles** (V4.1) |
| K1 blocking roles | attention, candidate_index | **attention only** |
| MPK target builder work | 2 builders, 2000–5000 lines each | **one builder, V4.1** |
| GLM table rows | active gate | data kept in `deepinfer/kernels.toml`, excluded from the gate |

Rules that follow:

1. The gate judges V4.1 only. A GLM or K3 row that fails or is unported does not block the gate.
2. GLM work already merged stays in the tree; nothing is deleted, so the collaborator porting GLM-5.3
   operators has a place to land later.
3. Any worker brief that still lists GLM as in-scope is stale; the V4.1 row set is the scope.
