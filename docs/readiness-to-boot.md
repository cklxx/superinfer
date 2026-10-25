# Readiness to boot 8×H200

Measured 2026-10-25 on this machine (RTX 4070 Ti SUPER, SM89; no H200; `.venv` has no torch, CPU torch
in the SM90 worktree venv), at `main` after the boot round (`docs/reports/boot-readiness.md` lists the
commits). Every output below is pasted from a real run. A failing row lowers `SERVICE-GATE` and blocks
the rental. The words `LOCAL-CHECK`, `SERVICE-GATE` and `RENTAL` mean what `docs/vocabulary.md` says.

Scope of the rental decision: one 8×H200 session running `docs/boot-plan.md` (DeepSeek-V4.1-Flash,
revision `1bae0e10`). GLM-5.3 and Kimi-K3 cannot be served on this boot. Row 2 says why, and what each
needs.

| # | Criterion | Command | Result |
|---|---|---|---|
| 1 | No contract drift | `pytest -q tests/server/http/test_openapi_served.py tests/server/test_contract.py`; `python scripts/validate_openapi.py` | **PASS** |
| 2 | No local defect left from V1–V4 | the defect table below, each with its test | **PASS** |
| 3 | Preflight is one command with an exit code | `scripts/boot-check.sh` | **PASS** (exit 0, 7/7) |
| 4 | Dry-run for the real engine | `python -m superinfer.server --engine deepinfer --dry-run --model <dir> --ep 8` | **PASS** |
| 5 | GPU session plan with pass/fail and cost | `docs/boot-plan.md`; `pytest -q tests/server/test_boot_plan.py` | **PASS** (175 GPU-min) |
| 6 | Rollback | `docs/boot-plan.md` § Rollback; `scripts/node-clean-check.sh` | **PASS** |

SERVICE-GATE: 6/6

## 1 — No contract drift

`tests/server/http/test_openapi_served.py` checks, for each of the 8 routes:
- the served `/openapi.json` paths and methods equal `docs/openapi.yaml`;
- the status-code sets are equal, and media types and schemas are equal;
- each generating route serves a non-empty JSON 200 plus `text/event-stream`;
- live JSON and SSE bodies from every route (200s, 400s, 404, 500, 503, live abort) validate against the
  YAML schemas with `additionalProperties:false`, so no undeclared field gets through.

V1's two defects were the undeclared `disagg`/`disagg_reason` and the empty generating-route schemas with
a 422 the handler never returned. Both are covered there, and both fail on the old code (17 of 42 fail;
`docs/reports/boot-API.md`).

```console
$ .venv/bin/python -m pytest -q tests/server/http/test_openapi_served.py tests/server/test_contract.py
61 passed, 1 warning in 2.20s
$ .venv/bin/python scripts/validate_openapi.py
openapi: OK (8 paths, 32 schemas)
```

## 2 — No local defect left from V1–V4

| Report | Defect | Disposition | Test that fails on the old code | Commit |
|---|---|---|---|---|
| V1 | `/server_info` returns `disagg`, `disagg_reason`, which the YAML did not declare | fixed: required fields in pydantic and YAML | `test_openapi_served.py::test_server_info_declares_disagg` | `79511f0` |
| V1 | generating routes `response_model=None`: empty schema, no SSE, phantom 422 | fixed: JSON + SSE + 400/500/501/503 declared, 422 removed | `test_openapi_served.py::test_generating_200_has_json_schema_and_sse[*]`, `::test_served_status_codes_equal_yaml[*]` | `79511f0` |
| V2 | `docs/okr.md`'s probe count disagreed with the table, the probe and the parity test | fixed: every doc quotes `python -m superinfer.kernels.probe --summary`, which prints `58 kernel rows + 83 role rows` | `tests/server/kernels/test_probe.py::test_docs_quote_the_probe_summary` | `dd629ed` |
| V2 | SM90 Engram conversion rejected (`platform.py:271`). **The real V4.1 checkpoint has `engram_layer_ids=[1,14]`, so V4.1 could not start on H200 at all** | fixed: FP8 tables kept; UE8M0/32 scales requantized to FP32/128 at load, the layout SM90 DeepGEMM and DeepEP `EngramBuffer` consume | `tests/server/sm90/test_engram.py` (8 tests), `test_axes.py::test_sm90_engram_is_a_precision_conversion_not_a_refusal` | `b196f3a` |
| V2 | GLM and Kimi runtime factory is a TODO (`superinfer/models/ports/worker.py:8`) | **not fixed** (unimplemented feature, not used by this boot); see below | — | — |
| V3 | stage telemetry `queue_ms`, `prefill_ms`, `batch_size_max` always null | fixed for those three; `handoff_ms` needs a seam change (CHANGE-REQUESTS BOOT-V3) | `tests/server/observability/test_logging.py::test_live_stage_telemetry_is_measured` (+2) | `6456bb2` |
| V3 | native `_export()` omits the KV layout fingerprint, so `publish()` refuses it | fixed | `tests/server/adapter/test_runtime.py::test_native_export_carries_registered_layout_fingerprint[*]` | `6456bb2` |
| V3 | `superinfer/disagg/README.md` drift (timeouts, HTTP client) | fixed (documentation) | — | `6456bb2` |
| V3 | `_make_native_engine()` rejects prefix reuse (`:598`) and PD (`:603`); no network/device KV transport | **not fixed** (hardware + owner decision D-1); see below | — | — |
| V4 | `PlatformFacts.has()` validates against the default table even for an alternate table | fixed: facts carry their table's vocabulary | `tests/server/ortho/test_axes.py::test_alternate_table_capabilities_are_checked_against_that_table` | `b194c8c` |
| V4 | MPK `_create_backend` raises unconditionally (`mpk.py:57`) | **not fixed** (hardware + upstream Mirage); see below | — | — |

```console
$ .venv/bin/python -m pytest -q <the eight fixed-defect node ids above>
13 passed, 9 skipped, 1 warning in 0.39s          # 9 = torch tensor tests, run below
$ /home/ckl/projects/superinfer-wt/SM90/.venv/bin/python -m pytest -p no:cacheprovider -q \
    tests/server/sm90/test_engram.py tests/server/adapter/test_runtime.py -k "engram or fingerprint"
15 passed, 35 deselected, 1 warning in 1.25s
```

These items are left, each with the exact resource it needs. None is on the path `docs/boot-plan.md` runs.

- **GLM-5.3 runtime factory.** Needs 1,500–3,500 lines of engine code (checkpoint loader, KDA recurrent
  state, mHC, sampling), then 8×H200 with the GLM-5.3-Flash weights (~328 GB FP8) to validate HF logits
  and serving (sm90-gaps M8, 8 × 10 + 1 × 15 GPU-min). The dry-run shows it fits at `--ep 8`
  (54.5 GB weights + 33.3 GB KV/state per GPU). Owner: engine team.
- **Kimi-K3.** Deferred by the owner. The dry-run found that it cannot fit on H200 with this engine at
  all: the non-expert BF16 weights (~114 GB) are replicated on every DP rank, so even at `--ep 64` the
  weights alone are 136.97 GB/GPU, against a 119.85 GB budget. It needs tensor parallelism or FP8
  non-expert weights, and then 16×H200 on two nodes. Owner: engine team plus owner decision D-12.
- **Native PD and prefix reuse.** Needs the native block-table and first-token metadata bridge (C-2),
  retained-block ownership (C-1), a transport choice (D-1: Mooncake or NIXL), and 2 × 8×H200 with
  NVLink/RDMA. Owner: the owner for D-1, then the engine team.
- **MPK device backend.** Needs a Mirage `mpk` build on 1×H200 and a model builder that upstream does not
  have for V4.1/GLM (V4 E23/E24). Owner: research (O6, not a deliverable).

## 3 — Preflight is one command with an exit code

`scripts/boot-check.sh` does not stop at the first failure. It runs every row and exits 0 only when all of
them pass. The output below is verbatim, apart from the 14 per-route blackbox lines and the pytest
progress dots and warning lines. Re-run on this branch after the verdict rename:

```console
$ scripts/boot-check.sh; echo exit=$?
== gate
1162 passed, 224 skipped, 1 warning in 39.84s
== blackbox
blackbox: 14 passed, 0 failed
== openapi
openapi: OK (8 paths, 34 schemas)
== precision:deepseek_v4_1
OK precision: experts=fp8 (dequant-on-load from fp4), block=128x128, granularity=128, scales=fp32 (checkpoint ue8m0), index=fp8, mma=fp8xfp8, main_kv=fp8
MISSING: HBM: 577.67 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (smallest fitting --ep is 8); *.safetensors in tests/server/models/checkpoints/deepseek_v4_1; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; GPUs: layout has 1, deepseek_v4_1 needs ≥ 8
DRY-RUN: CONFIG OK
== precision:glm_5_3
OK precision: experts=fp8 (stored fp8), block=128x128, granularity=128, scales=float32 (checkpoint float32), index=fp8, mma=fp8xfp8
MISSING: HBM: 360.53 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (smallest fitting --ep is 8); *.safetensors in tests/server/models/checkpoints/glm_5_3; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; glm_5_3 runtime factory (superinfer/models/ports/worker.py; engine_architecture is None); GPUs: layout has 1, glm_5_3 needs ≥ 8
DRY-RUN: CONFIG OK
== precision:kimi_k3
OK precision: experts=bf16 (stored fp4), block=1x32, granularity=32, scales=e8m0 (checkpoint e8m0), index=none, mma=bf16xbf16
MISSING: HBM: 1650.60 GB/GPU exceeds 119.85 GB/GPU at 1 GPUs (no --ep up to 64 fits: at ep 64 weights alone are 136.97 GB/GPU, replicated on every DP rank); *.safetensors in tests/server/models/checkpoints/kimi_k3; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select; kimi_k3 runtime factory (superinfer/models/ports/worker.py; engine_architecture is None); GPUs: layout has 1, kimi_k3 needs ≥ 16
DRY-RUN: CONFIG OK
== fit:deepseek_v4_1@8xH200
MEMORY: fits — weights 81.96 GB/GPU, kv 2.69 GB/GPU, budget 119.85 GB/GPU (0.85 × 141 GB, 8 GPUs)

PASS gate
PASS blackbox
PASS openapi
PASS precision:deepseek_v4_1
PASS precision:glm_5_3
PASS precision:kimi_k3
PASS fit:deepseek_v4_1@8xH200
LOCAL-CHECK: PASS — 7/7 checks passed
exit=0
```

The precision rows read the real `config.json` of all three checkpoints, checked in at
`tests/server/models/checkpoints/` with revision and sha256. The blackbox row starts the stub server and
calls all 8 routes over real HTTP, JSON and SSE, validating every body against the YAML.
`tests/server/test_boot_check.py` proves that a failing row gives `LOCAL-CHECK: FAIL` without stopping
the run. `LOCAL-CHECK` is this machine's result only; it does not decide the rental.

## 4 — Dry-run for the real engine

On the node, `S0` runs it against the real weights directory and requires exit 0 with `MISSING: none`.
Here it runs against the config-only directory, so the weights, tokenizer and kernel packages are the
expected missing items (exit 2 means the config is OK and prerequisites are missing):

```console
$ python -m superinfer.server --engine deepinfer --dry-run --model tests/server/models/checkpoints/deepseek_v4_1 --ep 8
OK config: tests/server/models/checkpoints/deepseek_v4_1/config.json sha256=8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
OK family: deepseek_v4_1 (architecture DeepseekV41ForCausalLM)
OK precision: experts=fp8 (dequant-on-load from fp4), block=128x128, granularity=128, scales=fp32 (checkpoint ue8m0), index=fp8, mma=fp8xfp8, main_kv=fp8
OK kernels: 8 roles: attention=torch_sparse_attention, moe=m_grouped_fp8_fp4_gemm_nt_contiguous, gate=bf16_gemm_nt+moe_topk_gate, mhc=tile_kernels.mhc, index=fp8_fp4_mqa_logits(non-MX), candidate_index=torch_candidate_mqa_logits, decode_index=fp8_fp4_paged_mqa_logits|torch_candidate_mqa_logits, absorb_einsum=torch_bf16_einsum
OK memory: estimated from config fields for dp=8 ep=8 cp=1 (8 GPUs, max_num_seqs=256)
  routed experts: 67.96 GB/GPU — 40 layers x 48/384 experts x 3x5120x2304, fp8 (dequant-on-load from fp4)
  MTP/dspark routed experts: 1.70 GB/GPU — 3 layers x 16/128 experts, fp8
  shared experts: 1.52 GB/GPU — 43 layers x 1 x 3x5120x2304, fp8
  router gates: 0.16 GB/GPU — bf16 Wgate + fp32 biases
  attention: 5.53 GB/GPU — 43 layers, fp8 projections + bf16 compressor/indexer
  norms + mHC: 0.17 GB/GPU — 43 blocks, hc_mult=4
  embeddings + heads: 2.86 GB/GPU — vocab 129280 x 5120 embed + head, bf16; MTP tied
  Engram tables: 24.58 GB/GPU — 2 layers x ~48,000,800 rows/GPU x 256 fp8 over 8 ranks; host RDMA storage, not HBM [not in HBM total]
  Engram scales: 0.77 GB/GPU — fp32, one per 1x128 block, on GPU
  Engram projections: 0.31 GB/GPU — fp8 6144x25600 per layer
  vision tower + projector: 0.97 GB/GPU — 32 ViT blocks, bf16
  KV + state: 2.69 GB/GPU — 256 seqs x 4096 tokens x 1650 B/token (fp8 main KV) + 308 state slots x 3.13 MB
  note: activations, CUDA graphs and DeepEP/Engram communication buffers are not modelled
MEMORY: fits — weights 81.96 GB/GPU, kv 2.69 GB/GPU, budget 119.85 GB/GPU (0.85 × 141 GB, 8 GPUs)
FAIL prerequisites: 10 missing
MISSING: *.safetensors in tests/server/models/checkpoints/deepseek_v4_1; model.safetensors.index.json; tokenizer.json; python package torch; python package deep_gemm; python package flash_mla; python package deep_ep; python package tile_kernels; python package tilelang; python package deep_select
DRY-RUN: CONFIG OK
exit=2
```

The dry-run does not import CUDA or load weights. A `sys.meta_path` blocker fails any import of torch,
triton or a native kernel package, and opening a `*.safetensors` file is made to fail. Under both, a run
on a fake complete checkpoint exits 0 with `MISSING: none`:

```console
$ .venv/bin/python -m pytest -q tests/server/test_dry_run.py::test_dry_run_imports_no_kernel_package_and_opens_no_weight
1 passed, 1 warning in 0.04s
```

The memory figures were cross-checked against a meta-device build of `V41Builder` with CPU torch
(`docs/reports/boot-DRY.md`). Activations, graphs and communication buffers are not modelled. The
remaining ~35 GB/GPU of headroom covers them, and S3 compares the estimate with `nvidia-smi` after load.

## 5 — GPU session plan

`docs/boot-plan.md` gives S0 → M1/M2/M3/M7 → S3 → Rollback. Each step has the exact commands, an
acceptance number, an abort condition (numerical, load/capture, or OOM), a `timeout` cap, and the files to
keep. Budget: S0 24 + M1 15 + M2 20 + M3 10 + M7 10 + S3 96 = **175 GPU-min (2.92 GPU-hours)**.
The node is billed whole, about 38 min of wall clock, which is ≈ 5.1 node-GPU-hours. The four metrics
come from one command: `python -m superinfer.bench serve --url URL --runs 5 --warmup 1` → `BENCH: ttft_ms=… p50_ms=… p95_ms=… tok_s=…`.

`tests/server/test_boot_plan.py` checks three things: each row's GPU-min equals GPUs × cap and the total is
≤ 180; each M step's cap equals the harness's own budget and its `timeout`; and every script and module
the plan names exists. On CPU, all four kernel harnesses pass against the real V4.1 shapes:

```console
$ .venv/bin/python -m pytest -q tests/server/test_boot_plan.py
3 passed
$ $TORCH_PY -m superinfer.bench kernels m1 --model tests/server/models/checkpoints/deepseek_v4_1 --device cpu | tail -1
M1: PASS — kernel_rms_rel_err=0.001672 (threshold 0.01) 0.36 min [cpu]
```

M2 passes at max_abs_err 9.8e-4, M3 at top-k overlap 0.967 (synthetic data), and M7 at rms_rel_err 0.00169
(`docs/reports/boot-BENCH.md`). The CUDA code paths have not run anywhere yet. Their first execution is
M1–M7 on the node, behind S0's probe gate (`scripts/probe_gate.py`) and the harness's own SM90 refusal.

## 6 — Rollback

`docs/boot-plan.md` § Rollback lists what to tear down (processes, weights, HF token), what to keep
(`$OUT`, the commit, optionally the JIT cache), and the proof. The proof is `scripts/node-clean-check.sh`,
which exits 0 only on `NODE: CLEAN`. It checks for:
- no superinfer/deepinfer process;
- no GPU compute process;
- every GPU at ≤ 1024 MiB;
- no leftover `/dev/shm` segments;
- no HF token;
- the weights directory gone.

`tests/server/test_node_clean_check.py` covers the clean case and the dirty case (5 failing checks).
Run on this workstation, the script first caught two stub servers this round had left running. After
they were stopped it reports the workstation's own desktop streamer and HF token. That is the correct
verdict for a machine that is not a rented node:

```console
$ scripts/node-clean-check.sh; echo exit=$?
PASS processes: none running
FAIL gpu-apps: 3465, /usr/bin/sunshine, 215 MiB
PASS gpu-memory: every GPU <= 1024 MiB
PASS shared-memory: no superinfer/deepinfer/nccl/torch segments in /dev/shm
FAIL credentials:  /home/ckl/.cache/huggingface/token
NODE: DIRTY — 2 check(s) failed
exit=1
```

## What an approving `RENTAL` line would and would not claim

Approval would mean it is safe to rent the node for this session. Every local check that can fail
before GPU time has passed, and every way the session can go wrong on the node has a numbered abort
condition that stops spending. It would not claim:
- that native kernels run on SM90 (S0's probe gate and the DeepEP Engram test decide that in the first
  3 minutes);
- the H200 memory, latency or quality numbers;
- GLM-5.3 or Kimi-K3 serving.

<!-- The owner ruled that kernels must be good before renting any GPU. The service half below is green; the kernel half is tracked in docs/boot-gate-kernel.md (K1-K7). -->
RENTAL: NO-GO — kernel gate K1–K6 open (docs/boot-gate-kernel.md); SERVICE-GATE: 6/6.
