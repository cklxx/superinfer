# LINT report — fact-fix row 6 (overloaded words)

Brief: `docs/brief-fact-fix-lint.md` (main checkout). Scope: row 6 of `docs/facts-fix-plan.md`.
Files changed: `scripts/check_vocabulary.py` (new), `scripts/gate.sh` (one step), this report.
No other owner's file was edited.

## What the lint checks

`scripts/check_vocabulary.py` scans every tracked `.md .py .sh .yaml .yml .toml .txt .html` file under
`docs/`, `scripts/`, `superinfer/` and `tests/` (tokenizer `fixtures/` are skipped). It does not scan
`docs/vocabulary.md`, which defines the banned words, or itself, or this report. It prints one
`file:line rule: text` line per violation. It ends with `VOCABULARY: CLEAN` (exit 0), or with
`VOCABULARY: <n> violations (...)` (exit 1).

| Rule | Fires on | Allowed |
|---|---|---|
| `go` | the token `GO` | `NO-GO` |
| `stub` | `stub`/`stubs` as a word, also inside identifiers (`stub_roles`, `triton_stub`, `CUDA_STUB_LIBRARY`) | `StubEngine`, `engine/stub.py`, `engine.stub`, `--engine stub`, `engine="stub"`, a `"stub"` literal, `stub-model`, `stub engine/server/instance`, `stub 引擎`, the engine choice lists `stub,deepinfer…` / `stub \| deepinfer` / `stub/router` / `deepinfer or stub`, `_build_stub` |
| `matrix` | `kernel 矩阵` / `kernel matrix` | when the same line names `docs/kernels.md`, quotes its title, or says kernel/role/probe/matrix rows |
| `mpk-family` | `family … mpk`, `mpk … family`, `[docs.mpk]` | inside `deepinfer/kernels.toml` |
| `model-family` | a `model_family` / `model-family` string literal that is not a `ModelFamily` value (read from `superinfer.models.registry`, not typed) | the three enum values |
| `count-kind` | Markdown only. A count of `rows`/`kernels`/`probes`/`lines`/`entries` on a line that names a table (a `.toml`/`.md` file, the probe, the kernel test map) | counts that give the kind: option, role, kernel row, role row, probe row, matrix row |
| `count-table` | Markdown only. A count of one of those kinds in a paragraph that names no table | the same paragraph names the table |

The rules are deliberately strict about `stub`. A bare "the stub" in prose is flagged even when the
author meant `StubEngine`. The word is used for at least six things in this tree: the test engine,
the group skeleton bodies, `RoleStub`, FlashInfer/Triton/DeepGEMM test doubles, the CUDA stub library
and the byte tokenizer. A regex cannot tell them apart. Writing `StubEngine` can.

Check that it fails on a banned usage. The input files are written in `/tmp/vocab-demo/`:

```text
$ .venv/bin/python scripts/check_vocabulary.py /tmp/vocab-demo/bad.md; echo "exit=$?"
/tmp/vocab-demo/bad.md:2 go: BOOT-CHECK: GO
/tmp/vocab-demo/bad.md:3 stub: DeepInfer = stub
/tmp/vocab-demo/bad.md:4 matrix: the kernel 矩阵 has 58 rows from the probe
/tmp/vocab-demo/bad.md:4 count-kind: the kernel 矩阵 has 58 rows from the probe
/tmp/vocab-demo/bad.md:5 mpk-family: {"model_family": "mpk"}
/tmp/vocab-demo/bad.md:6 model-family: model_family="llama"
VOCABULARY: 6 violations (count-kind 1, go 1, matrix 1, model-family 1, mpk-family 1, stub 1)
exit=1
$ .venv/bin/python scripts/check_vocabulary.py /tmp/vocab-demo/good.md; echo "exit=$?"
VOCABULARY: CLEAN
exit=0
```

## How the gate uses it

The tree is not clean yet, and the fixes belong to DOCNUM and FACTS. So `scripts/gate.sh` runs
`check_vocabulary.py --known docs/reports/fact-lint.md`. That mode reads the per-(file, rule) counts
between the KNOWN markers below. It fails only when a (file, rule) pair goes over its known count, so
a new banned usage turns the gate red. A fix prints a `FIXED:` line and keeps the gate green. Once the
owners have merged their fixes, regenerate the block with:

```text
.venv/bin/python scripts/check_vocabulary.py --write-known docs/reports/fact-lint.md
```

Once the block is empty, the gate prints `VOCABULARY: CLEAN`. The table and the list below come from
that command; none of it was typed.

## Handoff

The brief says to hand these over, not fix them. Routing:

- **DOCNUM** (rows 1, 2, 3, 5): every `docs/` line. That covers `go` (the `BOOT-CHECK: GO` /
  `VERDICT: GO` family across `readiness-to-boot.md`, `boot-plan.md`, the boot briefs and reports),
  `count-kind` / `count-table` (56/57/58 "rows", the "37 roles" header in `kernels-ranking.md`, the
  "OK kernels: N roles" output pasted into reports), `matrix`, and `stub` in prose. That includes the
  `internal-api.md:115-117` status column, which is row 5 itself. Also `scripts/boot-check.sh:3,68`
  and `tests/server/test_boot_check.py:38`, which produce and pin `BOOT-CHECK: GO` (row 1: "every
  producer prints its own word", here `LOCAL-CHECK: PASS`).
- **FACTS** (row 4, the table facts): `mpk-family`. `deepinfer/kernels.toml` makes `mpk` a probe
  family, and `tests/server/kernels/test_table.py:138,154` mirrors that. The docs that call it a family
  (`reports/group-G.md`, `verify/V2.md:180`, `verify/V4.md:775`, `brief-ortho-B.md:57`) follow from it.
  `model-family` at `tests/server/router/test_engine.py:171` uses `"other"` as a mismatch value.
- **No owner in the plan, for the lead**: `stub` in code and tests. These are `stub_roles.py`/`RoleStub`,
  `triton_stub`, the FlashInfer stub module, `scripts/gen_stub.sh` (CUDA stub library), the "byte stub"
  comment in `tokenizer_manager.py:131`, and `blackbox.py:164`. A rename here touches test files and
  `scripts/`, which no fact-fix brief owns.

## Known violations

<!-- KNOWN:BEGIN -->
| file | rule | count |
|---|---|---|
| `docs/api.md` | `stub` | 1 |
| `docs/boot-plan.md` | `go` | 2 |
| `docs/boot/BENCH.md` | `stub` | 1 |
| `docs/boot/DRY.md` | `go` | 1 |
| `docs/boot/DRY.md` | `stub` | 1 |
| `docs/brief-arch-page.md` | `stub` | 2 |
| `docs/brief-attn.md` | `stub` | 3 |
| `docs/brief-boot.md` | `go` | 4 |
| `docs/brief-common.md` | `stub` | 1 |
| `docs/brief-group-A.md` | `stub` | 1 |
| `docs/brief-group-B.md` | `stub` | 1 |
| `docs/brief-group-D.md` | `stub` | 2 |
| `docs/brief-group-F.md` | `stub` | 2 |
| `docs/brief-group-G.md` | `stub` | 1 |
| `docs/brief-integration.md` | `stub` | 3 |
| `docs/brief-kg-attn.md` | `stub` | 2 |
| `docs/brief-ortho-B.md` | `mpk-family` | 1 |
| `docs/brief-ortho.md` | `count-kind` | 1 |
| `docs/brief-program-lead.md` | `go` | 3 |
| `docs/brief-program-lead.md` | `stub` | 1 |
| `docs/facts-fix-plan.md` | `count-kind` | 1 |
| `docs/facts-fix-plan.md` | `go` | 2 |
| `docs/facts-fix-plan.md` | `stub` | 2 |
| `docs/internal-api.md` | `stub` | 5 |
| `docs/kernels.md` | `stub` | 1 |
| `docs/okr.md` | `matrix` | 1 |
| `docs/parallel-plan.md` | `matrix` | 1 |
| `docs/parallel-plan.md` | `stub` | 3 |
| `docs/readiness-to-boot.md` | `count-table` | 1 |
| `docs/readiness-to-boot.md` | `go` | 4 |
| `docs/reports/arch-intent.md` | `stub` | 1 |
| `docs/reports/arch-page.md` | `matrix` | 1 |
| `docs/reports/arch-page.md` | `stub` | 2 |
| `docs/reports/attn-sm90.md` | `count-kind` | 2 |
| `docs/reports/attn-sm90.md` | `stub` | 6 |
| `docs/reports/boot-BENCH.md` | `stub` | 4 |
| `docs/reports/boot-DRY.md` | `count-table` | 4 |
| `docs/reports/boot-DRY.md` | `go` | 3 |
| `docs/reports/boot-DRY.md` | `stub` | 1 |
| `docs/reports/boot-V3.md` | `stub` | 1 |
| `docs/reports/boot-readiness.md` | `count-kind` | 1 |
| `docs/reports/boot-readiness.md` | `go` | 2 |
| `docs/reports/group-A.md` | `stub` | 4 |
| `docs/reports/group-B.md` | `stub` | 2 |
| `docs/reports/group-C.md` | `stub` | 1 |
| `docs/reports/group-D.md` | `stub` | 4 |
| `docs/reports/group-E.md` | `matrix` | 1 |
| `docs/reports/group-F.md` | `stub` | 5 |
| `docs/reports/group-G.md` | `mpk-family` | 2 |
| `docs/reports/group-G.md` | `stub` | 3 |
| `docs/reports/group-PD.md` | `stub` | 2 |
| `docs/reports/index-paged-decode.md` | `stub` | 2 |
| `docs/reports/integration.md` | `stub` | 5 |
| `docs/reports/kernel-einsum.md` | `count-table` | 1 |
| `docs/reports/kernel-gate.md` | `stub` | 1 |
| `docs/reports/kernels-ranking.md` | `count-table` | 2 |
| `docs/reports/kg-attn.md` | `stub` | 2 |
| `docs/reports/lab-harden.md` | `stub` | 1 |
| `docs/reports/ortho.md` | `count-kind` | 4 |
| `docs/reports/spec.md` | `stub` | 5 |
| `docs/research/research-sm90-opts.md` | `count-kind` | 1 |
| `docs/reviews/mpk.md` | `count-kind` | 1 |
| `docs/reviews/pd-logging.md` | `stub` | 4 |
| `docs/round1-report.md` | `stub` | 6 |
| `docs/server-architecture.md` | `stub` | 1 |
| `docs/site/index.html` | `matrix` | 1 |
| `docs/site/index.html` | `stub` | 8 |
| `docs/todo.md` | `stub` | 5 |
| `docs/verify-protocol.md` | `stub` | 2 |
| `docs/verify/V1.md` | `stub` | 13 |
| `docs/verify/V2.md` | `count-kind` | 2 |
| `docs/verify/V2.md` | `mpk-family` | 1 |
| `docs/verify/V2.md` | `stub` | 12 |
| `docs/verify/V3.md` | `stub` | 4 |
| `docs/verify/V4.md` | `count-kind` | 1 |
| `docs/verify/V4.md` | `mpk-family` | 1 |
| `docs/verify/V4.md` | `stub` | 5 |
| `docs/verify/V5.md` | `count-kind` | 2 |
| `docs/verify/V5.md` | `mpk-family` | 1 |
| `docs/verify/V5.md` | `stub` | 6 |
| `docs/vllm-reuse.md` | `stub` | 2 |
| `scripts/blackbox.py` | `stub` | 1 |
| `scripts/boot-check.sh` | `go` | 2 |
| `scripts/gen_stub.sh` | `stub` | 4 |
| `superinfer/disagg/README.md` | `stub` | 1 |
| `superinfer/managers/tokenizer_manager.py` | `stub` | 1 |
| `superinfer/server/args.py` | `stub` | 1 |
| `tests/server/bench/test_serve.py` | `stub` | 2 |
| `tests/server/disagg/stub_roles.py` | `stub` | 2 |
| `tests/server/disagg/test_failures.py` | `stub` | 1 |
| `tests/server/disagg/test_orchestrate.py` | `stub` | 3 |
| `tests/server/http/test_conformance.py` | `stub` | 1 |
| `tests/server/http/test_speculation.py` | `stub` | 1 |
| `tests/server/kernels/test_table.py` | `mpk-family` | 2 |
| `tests/server/lab/test_draft_sweep.py` | `stub` | 4 |
| `tests/server/router/test_engine.py` | `model-family` | 1 |
| `tests/server/router/test_processes.py` | `stub` | 2 |
| `tests/server/sm90/test_flashinfer_attention.py` | `stub` | 2 |
| `tests/server/sm90/test_flashinfer_graph.py` | `stub` | 1 |
| `tests/server/sm90/test_indexer.py` | `stub` | 2 |
| `tests/server/test_boot_check.py` | `go` | 1 |
| `tests/server/test_group_tags.py` | `stub` | 1 |
| `tests/server/text/test_tokenizer_manager.py` | `stub` | 1 |
| total | | **246** |

```text
docs/api.md:226 stub: | `stub` | any `k` (simulated: drafts `min(k, remaining - 1)`, misses every 4th position) |
docs/boot-plan.md:41 go: Run on any machine. Do not rent until P1 prints GO.
docs/boot-plan.md:45 go: scripts/boot-check.sh                       # must end: BOOT-CHECK: GO — 7/7 checks passed
docs/boot/BENCH.md:60 stub: paste a real `bench serve` run against the stub and a real `bench kernels m1 --device cpu` run.
docs/boot/DRY.md:57 stub: 2. `blackbox` — `$PY scripts/blackbox.py` (all 8 routes over real HTTP against the stub; written by BOOT-API)
docs/boot/DRY.md:65 go: `BOOT-CHECK: GO — <n>/<n> checks passed` / `BOOT-CHECK: NO-GO — <k>/<n> failed: <names>`.
docs/brief-arch-page.md:21 stub: kernel rows, stubs). No invented figures.
docs/brief-arch-page.md:32 stub: non-DeepInfer implementation must do (this is why MPK and the stub both fit).
docs/brief-attn.md:32 stub: - a shape/contract test with a stub module injected into `sys.modules` that asserts the exact
docs/brief-attn.md:34 stub: signature. If FlashInfer cannot be pip-installed here, the stub is the test.
docs/brief-attn.md:46 stub: `docs/reports/attn-sm90.md`: the inventory table, LOC changed, the resolver test result, the stub
docs/brief-boot.md:6 go: dispatch codex workers, and merge. You may NOT declare GO without evidence, and you may NOT leave a
docs/brief-boot.md:26 go: ## Definition of GO — all six, each with a command
docs/brief-boot.md:40 go: GO/NO-GO line. Exit 0 only when every check passes.
docs/brief-boot.md:67 go: VERDICT: GO — 8×H200 boot approved, <n> checks green, 0 NO-GO rows.
docs/brief-common.md:37 stub: | D-13 | MPK ships as an engine implementation behind the frozen `Engine` seam, proven against the stub contract. No claim that it serves a real model. |
docs/brief-group-A.md:18 stub: - The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
docs/brief-group-B.md:18 stub: - The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
docs/brief-group-D.md:9 stub: Implement every task `T-D*`: the four policies, `chain_hashes`, `PrefixIndex`, `BackendPools.validate`, `RouterEngine`, `InstanceClient`, `_build_router`. Route
docs/brief-group-D.md:18 stub: - The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
docs/brief-group-F.md:9 stub: Implement every task `T-F*`: `LoopbackTransfer` over host buffers, `make_kv_transfer`, `mint_room`, `run_pd`, and the PD role hook wiring that group C consumes.
docs/brief-group-F.md:18 stub: - The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
docs/brief-group-G.md:18 stub: - The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
docs/brief-integration.md:22 stub: group A implemented that check in `superinfer/engine/stub.py`. The test is wrong, not the stub:
docs/brief-integration.md:23 stub: fix the test to use a PREFILL-role stub or no disagg, and keep the contract.
docs/brief-integration.md:25 stub: round-1 stub response for a route that group A now implements. Decide from `docs/openapi.yaml`
docs/brief-kg-attn.md:5 stub: Read `docs/reports/attn-sm90.md` (it records the FlashInfer 0.7.2.post1 signatures and the vLLM `flashinfer_mla_sparse_sm90.py` approach: plan per step outside 
docs/brief-kg-attn.md:10 stub: - Tests in a new file `tests/server/sm90/test_flashinfer_graph.py`, built on a stub with the recorded signatures (copy the stub pattern; do not edit the existin
docs/brief-ortho-B.md:57 mpk-family: `{f.value for f in ModelFamily} | {"mpk"}`, and every `families.*` key must be a `ModelFamily` value.
docs/brief-ortho.md:20 count-kind: `superinfer/models/ports/h200.py`, and the 56 rows of `docs/kernels.md`. They can drift, and
docs/brief-program-lead.md:21 stub: 6. Never report a percentage. Report counts: items closed, tests added, stubs remaining, gate line.
docs/brief-program-lead.md:34 go: | `scripts/boot-check.sh` | one command, exit 0 only when all six GO criteria pass |
docs/brief-program-lead.md:39 go: When P0 is green, `docs/readiness-to-boot.md` ends with one line: `VERDICT: GO`. Until then it says
docs/brief-program-lead.md:59 go: ### P3 — only after a GO and a rental
docs/facts-fix-plan.md:8 go: | 1 | `GO` means three things | `readiness-to-boot.md:229` NO-GO, `boot-check.sh` prints `BOOT-CHECK: GO`, old report prints service 6/6 GO | use the three verd
docs/facts-fix-plan.md:9 count-kind: | 2 | probe counts 56/57/58, and the real emission is 141 lines | `test_table.py:165,237` pin 58 kernel rows; `okr.md` 57; `readiness-to-boot.md` 56; probe emit
docs/facts-fix-plan.md:12 stub: | 5 | engine status table stale | `internal-api.md:115` DeepInfer = stub, `:116` MPK = stub | rewrite with `implemented` / `partial` / `no backend`, and add `Ro
docs/facts-fix-plan.md:13 go: | 6 | overloaded words | role/probe/stub/mpk/model_family/engine/GO | `docs/vocabulary.md` (written) plus a lint | `scripts/check_vocabulary.py` fails on a bann
docs/facts-fix-plan.md:13 stub: | 6 | overloaded words | role/probe/stub/mpk/model_family/engine/GO | `docs/vocabulary.md` (written) plus a lint | `scripts/check_vocabulary.py` fails on a bann
docs/internal-api.md:95 stub: Contract for every implementation. Items 1, 3, 4 and 5 are tested against the stub today
docs/internal-api.md:115 stub: | `DeepInferEngine(config, dp_policy, kv_transfer)` | `engine/deepinfer_adapter.py` | C | stub |
docs/internal-api.md:116 stub: | `MPKEngine(config)` | `engine/mpk.py` | G | stub |
docs/internal-api.md:117 stub: | `RouterEngine(pools, prefill_policy, decode_policy, poll_interval_s)` | `router/engine.py` | D | stub |
docs/internal-api.md:139 stub: def build_runtime(args: ServerArgs) -> Runtime     # stub branch implemented
docs/kernels.md:164 stub: registry/tokenizer seams; these other groups' stubs remain untouched. It uses one device and a
docs/okr.md:139 matrix: | H200 上 kernel 矩阵定稿（19 个 TODO） | 表已冻结，值未实测 | 1×H200，`probe` 一轮 | 能：probe 在 SM89 上跑，验证门是真的会拒（V5） |
docs/parallel-plan.md:38 stub: | Group | Scope | Stubs (round 1) | Needs GPU for acceptance |
docs/parallel-plan.md:46 matrix: | G | kernel probe + H200 kernel matrix, MPK engine | 12 | probe no; MPK yes |
docs/parallel-plan.md:63 stub: - The engine conformance suite (T-A1), plus stub support for contract items 2 and 6.
docs/parallel-plan.md:210 stub: instances whose PREFILL/DECODE roles are emulated by the stub.
docs/readiness-to-boot.md:112 go: BOOT-CHECK: GO — 7/7 checks passed
docs/readiness-to-boot.md:132 count-table: OK kernels: 8 roles: attention=torch_sparse_attention, moe=m_grouped_fp8_fp4_gemm_nt_contiguous, gate=bf16_gemm_nt+moe_topk_gate, mhc=tile_kernels.mhc, index=fp
docs/readiness-to-boot.md:218 go: ## What GO does and does not claim
docs/readiness-to-boot.md:220 go: GO means it is safe to rent the node for this session. Every local check that can fail before GPU time
docs/readiness-to-boot.md:222 go: spending. GO does not claim:
docs/reports/arch-intent.md:184 stub: | `engine/` | 1660 | 1408 (`base`, `types`, `stub`, `ipc`, `deepinfer_adapter`) | 252 (`mpk.py`, wrong shape, §7) | 0 | `AsyncLLM` / `EngineCore` / `core_client
docs/reports/arch-page.md:19 stub: what every implementation must do, and how Stub, MPK and Router fill it. Then the conformance
docs/reports/arch-page.md:52 stub: | stubs | `grep -rn "raise NotImplementedError" superinfer --include='*.py' \| wc -l` | 0 |
docs/reports/arch-page.md:63 matrix: `docs/okr.md` says "19 个 TODO" for the kernel matrix. That 19 is every `TODO` in
docs/reports/attn-sm90.md:8 stub: last option. The adapter is proven only against a stub carrying FlashInfer 0.7.2.post1's recorded signatures.
docs/reports/attn-sm90.md:39 count-kind: | `docs/kernels.md` | +2 −1 | Rendered row; "58 rows" |
docs/reports/attn-sm90.md:74 stub: ### Stub contract test (same file, 7 tests)
docs/reports/attn-sm90.md:76 stub: Installing FlashInfer here is possible, but it pulls CUDA torch and a CUDA 13 toolchain, and its JIT kernels cannot run without a GPU. So the stub is the test.
docs/reports/attn-sm90.md:78 stub: **The stub.**
docs/reports/attn-sm90.md:79 stub: - `sys.modules["flashinfer.mla"]` is a stub whose `__init__`, `plan` and `run` parameter lists are copied from the 0.7.2.post1 wheel. `test_stub_carries_the_rec
docs/reports/attn-sm90.md:94 count-kind: $ .venv/bin/python -m superinfer.kernels.probe -> exit 0, 58 rows, all no_device
docs/reports/attn-sm90.md:103 stub: | Exact arguments against the 0.7.2.post1 signatures; CSR construction; sink/LSE algebra; empty-row masking; decode dequant into bf16 pages | **Proven here** ag
docs/reports/boot-BENCH.md:113 stub: tests/server/bench/test_serve.py::test_bench_against_stub[generate-token_range0]
docs/reports/boot-BENCH.md:114 stub: tests/server/bench/test_serve.py::test_bench_against_stub[completions-token_range1]
docs/reports/boot-BENCH.md:175 stub: ### Verbatim `bench serve` against the stub (real subprocess server)
docs/reports/boot-BENCH.md:264 stub: error. The route also times text-bearing SSE events and takes the token count from `usage`. Against the stub's
docs/reports/boot-DRY.md:36 go: `fit:deepseek_v4_1@8xH200`) and never stops early. It prints one PASS/FAIL line per row and a GO/NO-GO line.
docs/reports/boot-DRY.md:61 stub: and projections 0.3147. The script is not checked in because it needs CPU torch and module stubs. The pure function
docs/reports/boot-DRY.md:153 count-table: OK kernels: 8 roles: attention=torch_sparse_attention, moe=m_grouped_fp8_fp4_gemm_nt_contiguous, gate=bf16_gemm_nt+moe_topk_gate, mhc=tile_kernels.mhc, index=fp
docs/reports/boot-DRY.md:180 count-table: OK kernels: 8 roles: attention=torch_sparse_attention, moe=m_grouped_fp8_fp4_gemm_nt_contiguous, gate=bf16_gemm_nt+moe_topk_gate, mhc=tile_kernels.mhc, index=fp
docs/reports/boot-DRY.md:207 count-table: OK kernels: 15 roles: flash_kda.prefill=flashkda_prefill|chunk_kda_with_fused_gate, kda.decode=fused_kda_decode|fused_recurrent_kda, causal_conv1d=causal_conv1d
docs/reports/boot-DRY.md:231 count-table: OK kernels: 13 roles: moe.marlin_mxfp4=marlin_mxfp4_w4a16, kimi_k3.attn_res=attn_res_triton, flash_kda.prefill_k3=flash_kda_prefill|fla_chunk_kda, kda.decode_k3
docs/reports/boot-DRY.md:293 go: BOOT-CHECK: GO — 7/7 checks passed
docs/reports/boot-DRY.md:313 go: (exit 0). Boot-check: `BOOT-CHECK: GO — 7/7 checks passed` (exit 0). The dry-run outputs above are byte-identical after the merge.
docs/reports/boot-V3.md:63 stub: `test_live_stage_telemetry_is_measured` sends two overlapping streaming requests to a live stub app
docs/reports/boot-readiness.md:3 go: Brief: `docs/brief-boot.md`. Verdict and evidence: `docs/readiness-to-boot.md` (**GO**, 6/6 rows).
docs/reports/boot-readiness.md:32 count-kind: | V2/V4: `docs/okr.md` 56 rows vs 57 | okr rewritten to the measured grades and counts | `dd629ed` | `tests/server/kernels/test_table.py::test_matrix_parity` (p
docs/reports/boot-readiness.md:118 go: BOOT-CHECK: GO — 7/7 checks passed
docs/reports/group-A.md:12 stub: Stub conformance passes for UNIFIED, PREFILL, DECODE and ROUTER roles. The stub now rejects
docs/reports/group-A.md:15 stub: Stub logprobs now include requested alternatives, and explicit stop ids survive `ignore_eos`.
docs/reports/group-A.md:27 stub: With the supplied B stubs, valid OpenAI generation still returns 501 with `code="group B"`;
docs/reports/group-A.md:35 stub: - Added 4 stub conformance cases, 30 protocol cases, 13 native HTTP cases and 27 OpenAI HTTP
docs/reports/group-B.md:84 stub: stubs. Only group B owned paths plus this required report changed; `deepinfer/`,
docs/reports/group-B.md:169 stub: uses the tokenizer's first EOS as a start token. The byte stub therefore receives
docs/reports/group-C.md:13 stub: | T-C3 | Native EngineArgs construction, environment/device setup before native imports, collective idle/step controls, multimodal forwarding, synchronous outpu
docs/reports/group-D.md:24 stub: fan-out. `_build_router` discovers backend model metadata; stub backends use the
docs/reports/group-D.md:111 stub: still stubs/absent in this checkout. Real subprocess verification uses the three
docs/reports/group-D.md:115 stub: wiring is tested without filling that stub; full PD generation awaits F.
docs/reports/group-D.md:116 stub: - **B/C:** Non-stub tokenizer loading and actual engine KV retention remain theirs.
docs/reports/group-E.md:21 matrix: kernel matrix. Worker dispatch and registration are tested. Concrete GPU runtime, 2-layer
docs/reports/group-F.md:28 stub: remain deferred. C's and D's stubs were not implemented or edited.
docs/reports/group-F.md:86 stub: | `tests/server/disagg/stub_roles.py` | 89 | 0 | 89 |
docs/reports/group-F.md:92 stub: enum variants and HTTP routes are unchanged. F's ten tagged stubs are gone;
docs/reports/group-F.md:93 stub: other groups' tagged stubs remain.
docs/reports/group-F.md:116 stub: DeepSeek encoding do not block the host-buffer/stub proof and were not guessed.
docs/reports/group-G.md:8 mpk-family: unknown architecture coverage have explicit results/details. MPK uses family `mpk` because
docs/reports/group-G.md:67 stub: its detail reports that torch is absent. The final grep found no group-G stubs. Output tail:
docs/reports/group-G.md:70 mpk-family: {"model_family": "mpk", "kernel": "mirage.persistent_kernel", "status": "no_device", "device_capability": null, "detail": "CUDA device unavailable: ModuleNotFou
docs/reports/group-G.md:115 stub: - Group **E/B** registry resolution/tokenizer loading are still their original stubs in this
docs/reports/group-G.md:122 stub: No additional round-1 source defect outside G's stubs was exposed by the gate. The initial
docs/reports/group-PD.md:127 stub: The group-F stub grep had no matches. The warning is Starlette's deprecated BlockingPortal
docs/reports/group-PD.md:145 stub: | `tests/server/disagg/stub_roles.py` | +4 / -2 |
docs/reports/index-paged-decode.md:146 stub: a stub dense kernel that writes garbage past each row's length, and an exact match to the torch
docs/reports/index-paged-decode.md:234 stub: and the bridge's gather and dispatch on CPU with a stub DeepGEMM. What remains for an H200:
docs/reports/integration.md:13 stub: | `test_completion_mapping_and_stub_usage`: disaggregation on a unified stub | 1 | Construct the stub with `EngineRole.PREFILL`, preserving disaggregation mappi
docs/reports/integration.md:57 stub: 1. `tests/server/text/test_tokenizer_manager.py::test_completion_mapping_and_stub_usage`:
docs/reports/integration.md:60 stub: raise `ValueError`.” The unified stub's rejection was correct. Use a PREFILL
docs/reports/integration.md:61 stub: stub; retain the room, sampling, emitted text, logprob and usage checks.
docs/reports/integration.md:78 stub: **16**, while `docs/internal-api.md:113` describes stub prompt replay.
docs/reports/kernel-einsum.md:79 count-table: Without a device it reports every table platform (74 role rows here). With a device it reports
docs/reports/kernel-gate.md:11 stub: | K2 | **green on its acceptance; real FA3 unverified** | `pytest -q tests/server/sm90/test_flashinfer_attention.py tests/server/kernels/test_candidate_resoluti
docs/reports/kernels-ranking.md:8 count-table: ## Row counts by delta class (37 roles)
docs/reports/kernels-ranking.md:41 count-table: **32 of 37 roles** have a best known SM90 implementation that is callable from Python without
docs/reports/kg-attn.md:90 stub: The new stub pins the recorded constructor, `plan`, and `run` signatures and
docs/reports/kg-attn.md:204 stub: merging when work becomes empty; the CPU stub cannot prove this. Run memory
docs/reports/lab-harden.md:116 stub: against the stub server. The stub run uses one client per draft length. It checks lossless tokens,
docs/reports/ortho.md:29 count-kind: | `kernel_names()`, `moe_kernel()`, `decode_index_kernel()`, the 4 boolean selectors | role options in `deepinfer/kernels.toml` (8 DeepSeek roles, 23 options) |
docs/reports/ortho.md:30 count-kind: | `superinfer/kernels/probe.py` `_KERNELS` (56 literal rows) | `[[probe]]` rows in the table (57 rows), read via `superinfer/kernels/table.py` (43 lines) | `pro
docs/reports/ortho.md:31 count-kind: | 56 hand-written rows in `docs/kernels.md` | rendered between `<!-- kernels:<family> -->` markers by `superinfer/kernels/render.py` (57 lines) | docs diff +20/
docs/reports/ortho.md:57 count-kind: the 56 rows. It is now row 57, so the probe/table pin moved 56 → 57 on purpose.
docs/reports/spec.md:18 stub: | stub | any `k` (simulated draft-and-verify) | `superinfer/engine/stub.py` |
docs/reports/spec.md:62 stub: (The chat chunk ids are elided with `...` here. The reasoning text is the byte stub replaying the
docs/reports/spec.md:95 stub: | exact `max_new_tokens` | `test_exact_max_new_tokens_never_overshoots` (budget 1..10 × k), `test_stub_engine_itself_drafts_within_the_budget`, `test_server_cut
docs/reports/spec.md:99 stub: With the stub's draft clamp disabled, the engine-level test fails 18 of its 30 cases. The HTTP-level test
docs/reports/spec.md:112 stub: does not mix per-request state between concurrent requests. It does not prove kernel invariance: the stub
docs/research/research-sm90-opts.md:66 count-kind: | 10 | **DeepGEMM FP8 grouped GEMM, contiguous layout** | Batches all experts into one GEMM with fixed N,K and per-expert M offsets | [P] DeepGEMM "up to **1550
docs/reviews/mpk.md:90 count-kind: The original group-G acceptance explicitly authorized a deterministic fake backend, not GPU inference (`docs/brief-group-G.md:9–13`). All three files under `tes
docs/reviews/pd-logging.md:38 stub: | Normal completion | Destination polling performs the copy and marks both source and destination DONE. Both sides must release their own bookkeeping; the route
docs/reviews/pd-logging.md:41 stub: | First-token metadata | `KVExport.first_token_id` and `num_tokens` exist, but `pull()`/`poll()` return no descriptor; the raw copy does not serialize those fie
docs/reviews/pd-logging.md:52 stub: | Decode dies mid-stream | **Simulated stream failure: yes. Actual PD decode process death during an active stream: no.** | `test_failure_after_first_delta_abor
docs/reviews/pd-logging.md:133 stub: Read-only source inspection covered the cited transfer, orchestrator, adapter, wire types, HTTP/client/router, native output bindings/statistics, and related se
docs/round1-report.md:3 stub: Round 1 was design only. No worker group was implemented. Every stub body is
docs/round1-report.md:54 stub: | Group | Scope | Stubs |
docs/round1-report.md:163 stub: engine implementation (stub needs no GPU)
docs/round1-report.md:286 stub: ### Every NotImplementedError in superinfer/ (119 group stubs + the app's 501 handler)
docs/round1-report.md:432 stub: ### Stub count per group
docs/round1-report.md:461 stub: 3d6f1c4 Add server skeleton (args, launch, app, entrypoint) and group stubs for balance, cache, disagg, router, kernels
docs/server-architecture.md:54 stub: | `managers/tokenizer_manager.py` | tokenize, send to scheduler over ZMQ, await detokenized output, abort, flush | `superinfer/managers/tokenizer_manager.py` (`
docs/site/index.html:314 stub: <p><strong>The process boundary is below the seam.</strong> So the stub and the router run with
docs/site/index.html:337 stub: <tr><th>Member</th><th>Who calls it</th><th>Every implementation must</th><th>Stub · MPK · Router</th></tr>
docs/site/index.html:344 stub: <td>Stub: fixed <code>EngineInfo(engine="stub")</code>. MPK: from <code>MPKEngineConfig</code>. Router: first backend's info, role <code>ROUTER</code>, smallest
docs/site/index.html:350 stub: <td>Stub: nothing to load. MPK: builds its device backend, which today raises (no Mirage loader, D-13). Router: checks every backend's <code>/health</code> and 
docs/site/index.html:362 stub: <td>Stub: replays prompt ids. MPK: one step per token from its backend. Router: <code>InstanceClient.generate</code>, or <code>run_pd</code> for PD.</td>
docs/site/index.html:392 stub: <p><strong>Why MPK and the stub both fit.</strong> The seam carries no DeepInfer type, and the
docs/site/index.html:399 stub: <p><b>Stub</b> every role: <code>tests/server/http/test_conformance.py</code></p>
docs/site/index.html:644 matrix: <p><strong>1×H200:</strong> the kernel matrix. The 15 TODO rows become measured rows.</p>
docs/site/index.html:709 stub: <tr><td>0 stubs</td><td><code>grep -rn "raise NotImplementedError" superinfer --include='*.py' | wc -l</code></td></tr>
docs/todo.md:28 stub: - `StubEngine` passes. That requires the stub to honour items 2 (close aborts) and 6 (disagg
docs/todo.md:44 stub: - The three handlers serve the stub, both streaming (SSE `GenerateChunk`, ending `data: [DONE]`)
docs/todo.md:109 stub: - Every example in `docs/api.md` returns the documented shape against the stub, both streaming
docs/todo.md:158 stub: - With a stub PREFILL and a stub DECODE instance, the output equals a unified stub's output for
docs/todo.md:201 stub: speaks `engine/ipc.py` messages and emits stub deltas. ZMQ runs over `ipc://` in a temp dir.
docs/verify-protocol.md:11 stub: trivially-stub bodies. A `NotImplementedError("group X")` anywhere is an automatic 部分 or
docs/verify-protocol.md:26 stub: - **完成**: all four hold, zero stubs in owned paths, every acceptance command green here.
docs/verify/V1.md:419 stub: prefill, batch-size and room fields are null when the stub cannot observe them;
docs/verify/V1.md:437 stub: functional stubs**. Supporting four files: **28 public functions/methods**, including
docs/verify/V1.md:438 stub: 10 interface signatures and 1 legitimate constant property; **0 functional stubs**.
docs/verify/V1.md:453 stub: long stub request active long enough to exercise concurrent abort and busy flush.
docs/verify/V1.md:464 stub: | GET `/v1/models` | 200 | No | `"object":"list"`, model `stub` |
docs/verify/V1.md:479 stub: The chat stub replays the encoded prompt's UTF-8 bytes. Its three-token budget ends
docs/verify/V1.md:539 stub: $ curl -sS -i --max-time 10 -H X-Request-Id:\ V1-completion -H Content-Type:\ application/json -d \{\"model\":\"stub\"\,\"prompt\":\"Hi\"\,\"max_tokens\":3\} ht
docs/verify/V1.md:551 stub: $ curl -sS -i --max-time 10 -H X-Request-Id:\ V1-chat -H Content-Type:\ application/json -d \{\"model\":\"stub\"\,\"messages\":\[\{\"role\":\"user\"\,\"content\
docs/verify/V1.md:582 stub: $ curl -sS -i -N --max-time 10 -H X-Request-Id:\ V1-completion-sse -H Content-Type:\ application/json -d \{\"model\":\"stub\"\,\"prompt\":\"Hi\"\,\"max_tokens\"
docs/verify/V1.md:605 stub: $ curl -sS -i -N --max-time 10 -H X-Request-Id:\ V1-chat-sse -H Content-Type:\ application/json -d \{\"model\":\"stub\"\,\"messages\":\[\{\"role\":\"user\"\,\"c
docs/verify/V1.md:626 stub: $ curl -sS -i --max-time 10 -H Content-Type:\ application/json -d \{\"model\":\"stub\"\,\"prompt\":\"Hi\"\,\"n\":2\} http://127.0.0.1:48645/v1/completions
docs/verify/V1.md:638 stub: $ curl -sS -i --max-time 10 -H Content-Type:\ application/json -d \{\"model\":\"stub\"\,\"messages\":\[\{\"role\":\"user\"\,\"content\":\"Hi\"\}\]\,\"n\":2\} ht
docs/verify/V1.md:686 stub: $ curl -sS -i --max-time 10 -H Content-Type:\ application/json -d \{\"model\":\"stub\"\,\"prompt\":\"Hi\"\,\"unknown_field\":1\} http://127.0.0.1:48645/v1/compl
docs/verify/V2.md:180 mpk-family: {"model_family": "mpk", "kernel": "mirage.persistent_kernel", "status": "no_device", "device_capability": null, "detail": "CUDA device unavailable: ModuleNotFou
docs/verify/V2.md:182 count-kind: Exit 0. **Every one of the 57 rows is `no_device`. This proves inventory routing, not kernel execution.** With no capability, `superinfer/kernels/probe.py:50-51
docs/verify/V2.md:286 stub: Exit 0. The complete AST scanner is in the proof index. It examines public named functions/methods (including nested definitions), excludes underscore-prefixed 
docs/verify/V2.md:501 stub: | `deepinfer/platform.py:394` | 1 | Abstract-style `get_distributed_options` raises; GPU/NPU implementations exist at `:425`, `:495`. It still prevents a zero-s
docs/verify/V2.md:531 stub: **E10 — Real localhost HTTP, stub engine, free port selected by socket bind.** Server started with `python -m superinfer.server --engine stub --port 33511`, the
docs/verify/V2.md:537 stub: | GET `/v1/models` | 200 | No | model id `stub` |
docs/verify/V2.md:546 stub: Chat uses the declared `max_completion_tokens` field. An initial request mistakenly used `max_tokens` and returned 400 (`body.max_tokens: Extra inputs are not p
docs/verify/V2.md:668 stub: | O2 family identification | 完成 | E2: 45 pass / 0 skip; E4: all three fixture architectures resolve; E6/E7: no resolver stub. Limited to identification. |
docs/verify/V2.md:669 stub: | O2 GLM layer plan | 完成 | E2: 45 pass / 0 skip; E4: 45 = 34 KDA + 11 MLA; no plan stub in E6/E7. |
docs/verify/V2.md:670 stub: | O2 Kimi layer plan | 完成 | E2: 45 pass / 0 skip; E4: 93 = 69 KDA + 24 MLA; dense MLP at 0; no plan stub in E6/E7. |
docs/verify/V2.md:673 stub: | O2 V4.1 unified real engine + eight routes | 部分 | E10: all eight routes 200 on stub, two expected negative errors; E1 exit 0; real H200 engine remains unverif
docs/verify/V2.md:675 count-kind: | O3 claimed 56-row probe | 部分 | E3/E4: actual 57 rows, all no_device, exactly aligned with TOML; E5 green. Literal 56-row claim is stale. Routing proven; kerne
docs/verify/V2.md:676 stub: | O3 rendered kernel documentation | 完成 | E5: check exit 0, 21 pass / 0 skip; E6/E7: no renderer/reader stub. Limited to generation/parity, not truth of unmeasu
docs/verify/V2.md:691 stub: | V4.1 serving | E10 uses a stub. The actual service constructs DeepInfer at `superinfer/server/launch.py:104`; this path with real weights/H200 is unverified. 
docs/verify/V2.md:696 stub: | Selector completeness | `deepinfer/platform.py:395` is a base NotImplementedError; pin/unpin no-ops are at `:380`, `:387`. Overrides exist, but the broad audi
docs/verify/V3.md:710 stub: 57	`tests/server/disagg/stub_roles.py` demonstrates these hooks using two distinct
docs/verify/V3.md:1067 stub: The four-token stub call emitted exactly two request records, admission and
docs/verify/V3.md:1068 stub: terminal. It has no router/adapter stage because the stub is called directly.
docs/verify/V3.md:1082 stub: | Capability self-report | 完成 for additive HTTP diagnostic | E3, E5, E7, E12: live stub reports false/reason; DeepInfer reason branch tested by relabeling a Stu
docs/verify/V4.md:330 stub: as unfinished implementations. Returned attributes are ordinary getters, not stubs.
docs/verify/V4.md:775 mpk-family: `mpk` probe family), docs-family keys match probe-family keys, and every option's
docs/verify/V4.md:1026 count-kind: | O5 ORT-B table/parser/render/drift tests | 完成, CPU/static scope | E05: all 10 table cases pass; E15 exit 0; E16 has 57 rows. E13 finds no trivial serving tabl
docs/verify/V4.md:1027 stub: | O5 ORT-C consumer migration | 部分 under the protocol | E07/E08: zero requested GPU-flag matches; E09: no legacy API; E05: all 94 SM90 cases pass on CPU. E10/E1
docs/verify/V4.md:1049 stub: cases or successful stub HTTP requests. `mpk.py:240–241` is also a constant cache-flush
docs/verify/V4.md:1052 stub: The complete residual O5 stub/TODO/rejection census is E10/E13. Its intentional
docs/verify/V4.md:1054 stub: regressions, but the protocol's broad zero-stub bar is not met. All hardware-gated
docs/verify/V5.md:20 count-kind: | O3 probe and table alignment | 完成; OKR says 56 rows | Current table and actual probe both have **57 rows**; no `no_device` rows |
docs/verify/V5.md:281 mpk-family: {"model_family": "mpk", "kernel": "mirage.persistent_kernel", "status": "not_built", "device_capability": [8, 9], "detail": "mirage:: ModuleNotFoundError: No mo
docs/verify/V5.md:544 count-kind: - The real probe detects the GPU in all 57 rows; one TileKernels quantization kernel really runs here.
docs/verify/V5.md:934 stub: stubs = []
docs/verify/V5.md:947 stub: stubs.append(f'{path}:{node.lineno} {prefix}{node.name}')
docs/verify/V5.md:949 stub: print(f'{path}: public trivial/empty bodies={len(stubs)}')
docs/verify/V5.md:950 stub: for stub in stubs:
docs/verify/V5.md:951 stub: print('  ' + stub)
docs/verify/V5.md:952 stub: total += len(stubs)
docs/vllm-reuse.md:105 stub: | **D16 — PD/disaggregation connector and NIXL** | [`vllm-project/vllm:vllm/distributed/kv_transfer/kv_connector/v1/base.py@65bc698356b4b0106630788536b6af6a9163
docs/vllm-reuse.md:132 stub: `tests/server/disagg/test_loopback.py:243`), and stub PD output must equal unified output
scripts/blackbox.py:164 stub: "instead of starting the stub; it is never stopped")
scripts/boot-check.sh:3 go: # one PASS/FAIL line per check, then BOOT-CHECK: GO or NO-GO. Exit 0 only when every check passes.
scripts/boot-check.sh:68 go: echo "BOOT-CHECK: GO — $total/$total checks passed"
scripts/gen_stub.sh:6 stub: CUDA_STUBS_DIR=$(python -c 'from torch.utils.cpp_extension import CUDA_HOME; print(f"{CUDA_HOME}/lib64/stubs")')
scripts/gen_stub.sh:7 stub: CUDA_STUB_LIBRARY="${CUDA_STUBS_DIR}/libcuda.so"
scripts/gen_stub.sh:8 stub: if [ -e "${CUDA_STUB_LIBRARY}" ]; then
scripts/gen_stub.sh:9 stub: export LD_PRELOAD="${CUDA_STUB_LIBRARY}"
superinfer/disagg/README.md:62 stub: `tests/server/disagg/stub_roles.py` demonstrates these hooks using two distinct
superinfer/managers/tokenizer_manager.py:131 stub: # Tokenizers without BOS (including the byte stub) may encode the
superinfer/server/args.py:57 stub: eng.add_argument("--engine", choices=ENGINES, default=_DEFAULTS.engine, help="engine implementation (stub needs no GPU)")
tests/server/bench/test_serve.py:84 stub: def test_bench_against_stub(tmp_path, route, token_range):
tests/server/bench/test_serve.py:104 stub: # Stub budget = max_model_len - prompt = 4 tokens < --output-len 16.
tests/server/disagg/stub_roles.py:55 stub: raise RuntimeError("stub KV import failed")
tests/server/disagg/stub_roles.py:75 stub: """InstanceClient-shaped in-process transport while D's HTTP client remains a stub."""
tests/server/disagg/test_failures.py:26 stub: from tests.server.disagg.stub_roles import EngineClient, RoleStub
tests/server/disagg/test_orchestrate.py:12 stub: from tests.server.disagg.stub_roles import EngineClient, RoleStub
tests/server/disagg/test_orchestrate.py:39 stub: def test_pd_output_equals_unified_stub_and_handoff_uses_host_buffers(sampling):
tests/server/disagg/test_orchestrate.py:206 stub: def test_aclose_aborts_both_and_reclaims_stub_slots():
tests/server/http/test_conformance.py:11 stub: def test_stub_conformance(role):
tests/server/http/test_speculation.py:4 stub: The stub drafts min(k, budget - emitted - 1) positions per decode step and misses every 4th output
tests/server/kernels/test_table.py:138 mpk-family: assert {family for family, key in keys} <= families | {"mpk"}
tests/server/kernels/test_table.py:154 mpk-family: family = "mpk"
tests/server/lab/test_draft_sweep.py:80 stub: def _stub_app(shift: int = 0):
tests/server/lab/test_draft_sweep.py:102 stub: """The stub honours any draft length losslessly, so every candidate matches the baseline's tokens."""
tests/server/lab/test_draft_sweep.py:107 stub: with TestClient(_stub_app()) as client:
tests/server/lab/test_draft_sweep.py:128 stub: with TestClient(_stub_app()) as same, TestClient(_stub_app(shift=1)) as shifted:
tests/server/router/test_engine.py:171 model-family: @pytest.mark.parametrize("difference", [{"model_id": "other"}, {"model_family": "other"},
tests/server/router/test_processes.py:1 stub: """Real stub + router subprocess coverage; native handlers remain owned by A."""
tests/server/router/test_processes.py:141 stub: def test_build_router_discovers_stub_tokenizer_without_network_model_load():
tests/server/sm90/test_flashinfer_attention.py:3 stub: FlashInfer cannot run here (CUDA-only JIT), so a stub `flashinfer.mla` stands in. Its `__init__`,
tests/server/sm90/test_flashinfer_attention.py:165 stub: def test_stub_carries_the_recorded_signatures():
tests/server/sm90/test_flashinfer_graph.py:148 stub: def test_kg_attn_graph_stub_pins_recorded_flashinfer_signatures():
tests/server/sm90/test_indexer.py:315 stub: def triton_stub(*args, block_table=None):
tests/server/sm90/test_indexer.py:319 stub: monkeypatch.setattr(paged_decode, "triton_paged_mqa_logits", triton_stub, raising=False)
tests/server/test_boot_check.py:38 go: assert verdict == "BOOT-CHECK: GO — 7/7 checks passed"
tests/server/test_group_tags.py:31 stub: # every stub was filled by the groups, so count is 0 here; the rule that matters
tests/server/text/test_tokenizer_manager.py:55 stub: def test_completion_mapping_and_stub_usage():
```
<!-- KNOWN:END -->

## Gate

`bash scripts/gate.sh` exits 0. Its vocabulary step and its last line:

```text
== vocabulary
VOCABULARY: 230 violations (count-kind 14, count-table 8, go 24, matrix 5, model-family 1, mpk-family 7, stub 171)
VOCABULARY: 0 new beyond docs/reports/fact-lint.md
== pytest
1155 passed, 224 skipped, 1 warning in 40.93s
```

A new banned usage turns the gate red. This was checked by appending a line to `docs/okr.md`, then
reverting it:

```text
$ echo "Service is GO." >> docs/okr.md; .venv/bin/python scripts/check_vocabulary.py --known docs/reports/fact-lint.md
docs/okr.md:207 go: Service is GO.
VOCABULARY: 231 violations (count-kind 14, count-table 8, go 25, matrix 5, model-family 1, mpk-family 7, stub 171)
NEW: docs/okr.md go +1
VOCABULARY: 1 new beyond docs/reports/fact-lint.md
exit=1
```

On merge into `main` (lead round, after `1a3d340`) the known block was regenerated with `--write-known`:
16 violations were already on `main` from commits made while this branch was open (`docs/verify/V5.md` 9,
`docs/brief-kg-attn.md` 2, `docs/reports/kg-attn.md` 2, `docs/reports/arch-intent.md`,
`docs/reports/kernel-gate.md`, `tests/server/sm90/test_flashinfer_graph.py` 1 each). They are handed to
their owners like the rest; no rule changed. Gate after the merge:

```text
VOCABULARY: 246 violations (count-kind 16, count-table 8, go 24, matrix 5, model-family 1, mpk-family 8, stub 184)
VOCABULARY: 0 new beyond docs/reports/fact-lint.md
1285 passed, 279 skipped, 1 warning in 41.19s
```
