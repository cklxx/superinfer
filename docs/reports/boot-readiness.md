# Boot-readiness round report

Brief: `docs/brief-boot.md`. Evidence: `docs/readiness-to-boot.md` (`SERVICE-GATE: 6/6`). This report makes no rental decision;
the only one is the `RENTAL:` line at the end of `docs/readiness-to-boot.md`.
Session plan: `docs/boot-plan.md`. Worker reports: `docs/reports/boot-{API,ENG,DRY,BENCH,V3}.md`.

## How the round ran

- **The codex dispatch failed, and Claude workers did the work instead.** `scripts/launch-group.sh` started
  five codex workers (API, ENG, DRY, BENCH, V3), one worktree each under
  `~/projects/superinfer-wt/BOOT-*`, with briefs in `docs/boot/`. None of them made a single model call.
  The cached codex access token had expired, and every refresh got
  `403 Forbidden ... unsupported_country_region_territory` (40 refresh failures per worker; they were
  killed with `EXIT=143`). Fixing that needs an interactive `codex login` from a supported region.
  The same five briefs then ran as Claude subagents in the same worktrees and branches.
- **The workers were integrated in dependency order**, with the gate green after every merge:
  V3 → API → ENG → BENCH → DRY.
- **Stash incident.** Every worktree shares one `refs/stash`, and my common rules had said "prove it with
  the fix stashed". At 02:10:55, BOOT-ENG's and BOOT-API's stashes crossed, so each worktree popped the
  other's changes. Nothing was lost: both stash commits were recovered (`e556de4`, `ffa75bc`) and checked
  byte-identical before the merges. The rule now requires a temporary worktree instead (`63c8e0d`).
- **The owner committed in parallel.** `bc72f29`, `9d101f8` and `755bc9e` add briefs to `main` (docs only,
  no conflict). This round did not touch them.

## Defects fixed

| Defect (report) | Fix | Commits | Test that fails on the old code |
|---|---|---|---|
| V4: `PlatformFacts.has()` checks the default table for an alternate table's facts | facts carry their table's vocabulary | `b194c8c` | `tests/server/ortho/test_axes.py::test_alternate_table_capabilities_are_checked_against_that_table` |
| V1: `/server_info` `disagg`/`disagg_reason` undeclared in the contract | required fields in `ServerInfo` and YAML; response built through the model | `c53ac95` `6a70d6c` (merge `79511f0`) | `tests/server/http/test_openapi_served.py::test_server_info_declares_disagg` |
| V1: generating routes advertise an empty schema, no SSE, a phantom 422 | JSON + SSE + 400/500/501/503 declared, 422 removed, YAML adds the 500 the code returns | `c53ac95` `6a70d6c` | `test_openapi_served.py::test_generating_200_has_json_schema_and_sse[*]`, `::test_served_status_codes_equal_yaml[*]`, `::test_live_*` (17 of 42 fail on the old code) |
| V2: the real V4.1 checkpoint is refused on SM90 (Engram) | FP8 tables kept; UE8M0/32 scales requantized to FP32/128 at load (max error 4.07e-6 of block max, bound 4.36e-6); scales gathered unpacked; `num_sf_packs` from precision | `58fc68f` `5b31752` (merge `b196f3a`) | `tests/server/sm90/test_engram.py` (8), `test_axes.py::test_sm90_engram_is_a_precision_conversion_not_a_refusal`, `test_profile.py::test_layout_refusal[engram_head_dim-96-…]` |
| V2/V4: `docs/okr.md` 56 rows vs 57 | okr rewritten to the measured grades and counts | `dd629ed` | `tests/server/kernels/test_table.py::test_matrix_parity` (pins 57) |
| V3: stage telemetry always null | `queue_ms`, `prefill_ms`, `batch_size_max` filled from the seam; `handoff_ms` documented as needing a seam change | `dca867c` `27e752a` (merge `6456bb2`) | `tests/server/observability/test_logging.py::test_live_stage_telemetry_is_measured`, `::test_router_stage_queue_starts_at_frontend_arrival`, `::test_decode_role_has_no_prefill_time` |
| V3: native `_export()` omits the layout fingerprint | descriptor carries the registered layout fingerprint; refuses without one | `f61e261` | `tests/server/adapter/test_runtime.py::test_native_export_carries_registered_layout_fingerprint[*]` |
| V3: disagg README drift | documentation | `fa43f83` | — |

New this round, for criteria 3–6:
- `--dry-run` and port precision, by BOOT-DRY: `fc70c57` `3f131bb` `a446c4c` (merges `a4fa4d3` `85a8e14`).
- `scripts/boot-check.sh`, by BOOT-DRY: `3f131bb`.
- `bench serve` and `bench kernels m1|m2|m3|m7`, by BOOT-BENCH: `3b21b12` `a9eb155` `80b4c6c` `646c6c6`
  (merge `f4ab569`).
- `scripts/blackbox.py` and `scripts/validate_openapi.py`, by BOOT-API: `6a70d6c`.
- Lead commits:
  - `blackbox.py --url`, to run against the real engine: `b308fb1`;
  - `scripts/probe_gate.py`: `c71b80d`;
  - `scripts/node-clean-check.sh`: `79c118a`, `8e00556`;
  - `docs/boot-plan.md` and its test: `1bed16b`;
  - the CR-BENCH-1 approval and the M1 gate change: `529b0eb`.

## Lead decisions that change what the workers delivered

- **M1 gate.** The briefed gate was FP8 vs BF16 ≤ 2e-2. That is below the E4M3 rounding floor, about
  0.038 on Gaussian data, which any correct W8A8 kernel shows, so M1 could never pass. M1 now gates
  `kernel_rms_rel_err` ≤ 1e-2: the kernel against fp32 math on the same FP8 operands, which catches wrong
  scale layouts and accumulation. The format error is recorded, and model quality is judged by the
  integrated NLL check, not by a GEMM threshold.
- **CR-BENCH-1 approved.** `superinfer/bench/kernels.py` reached deepinfer through an `importlib` helper
  the seam test cannot see. I deleted the bypass, and the seam test now allowlists `superinfer/bench/` by
  name, with imports inside functions only, still guarded by `test_no_module_level_heavy_imports`.
- **BOOT-ENG change requests approved.** These are the profile-gated `engram.py` and `containers.py`
  edits outside D-19, with SM100 unchanged and proved by a static test.

## The defects not fixed, and why

The brief expected two. There are three, and none is on the path the boot plan runs:

1. **GLM-5.3 / Kimi-K3 runtime factory** (`superinfer/models/ports/worker.py:8`). It is 1,500–3,500
   lines of engine code per family, and its done-definition is HF-logit and serving parity, which only
   8×H200 with the real weights can show. Writing it without that check would be an unverified claim. The
   dry-run also found that Kimi-K3 cannot fit on H200 with this engine: its non-expert BF16 weights are
   replicated on every DP rank, 136.97 GB/GPU even at EP64. That needs a TP or FP8 design decision first.
2. **Native PD and cross-request prefix reuse** (`deepinfer_adapter.py:598`, `:603`; no network or device
   KV transport). These need the native block-table/first-token bridge (C-2), retained-block ownership
   (C-1), the owner's D-1 transport decision (Mooncake or NIXL) and two NVLink/RDMA nodes. D-1 forbids
   guessing a fabric.
3. **MPK `_create_backend`** (`mpk.py:57`). It needs a Mirage `mpk` build on an H200 and a V4.1/GLM model
   builder that upstream does not have (V4 E23/E24). O6 is research, not a deliverable.

## `scripts/boot-check.sh` output (verbatim, `main` at `dd629ed`)

```text
== gate
  /home/ckl/projects/superinfer/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
834 passed, 90 skipped, 1 warning in 33.52s
== blackbox
PASS POST /generate 400 malformed json
PASS POST /requests/{request_id}/abort 404 unknown id
PASS POST /requests/{request_id}/abort 200 live request
PASS POST /cache/flush 200 idle
blackbox: 14 passed, 0 failed
== openapi
openapi: OK (8 paths, 32 schemas)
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

The last line was printed under the old verdict word; after the DOCNUM rename the script prints
`LOCAL-CHECK: PASS` for the same 7/7 (`docs/vocabulary.md`).

## GPU-hour estimate and how it was derived

| Step | GPUs | Cap (min) | GPU-min | Source of the number |
|---|---:|---:|---:|---|
| S0 node acceptance + DeepEP Engram/EP tests | 8 | 3 | 24 | estimate: two DeepEP tests incl. first DeepJIT compile, plus three CPU commands |
| M1 GEMM shapes and precision | 1 | 15 | 15 | `docs/reviews/sm90-gaps.md` M1 (3 warmup + 8 sweep + 4 profiling) |
| M2 attention chain | 1 | 20 | 20 | sm90-gaps M2 (5 + 10 + 5) |
| M3 indexer, kernel isolation | 1 | 10 | 10 | sm90-gaps M3 kernel isolation |
| M7 low-M GEMM | 1 | 10 | 10 | sm90-gaps M7 (2 + 4 + 4) |
| S3 real engine: load ≤ 7, routes 1, bench 2, memory + shutdown 2 | 8 | 12 | 96 | estimate: ~520 GB FP4/FP8 safetensors from local NVMe with FP4→FP8 dequant and graph capture; the bench is 6 × (2048-token prefill + 256 decode steps) |
| **Total** | | | **175** | 2.92 GPU-hours ≤ 3 |

- **Convention:** GPU-minutes are GPUs allocated × capped wall minutes, as in sm90-gaps. Every step runs
  under `timeout <cap>`, so the caps are hard limits, not hopes. `tests/server/test_boot_plan.py` checks
  the arithmetic and that each cap matches the harness's budget and its `timeout`.
- **Rental cost:** the node is billed whole for about 38 wall minutes (M1–M7 run concurrently on GPUs
  0–3), which is **≈ 5.1 node-GPU-hours**.
- **Session 2, not in this budget:** M3's integrated-quality half (8 × 15 = 120 GPU-min) and the
  serving/offline token-parity check (O0 criterion 3). Each needs its own 8-GPU model load.
- **Least certain number:** the S3 load time. Its 7-minute abort stops the spend if it is wrong. S3 also
  compares `nvidia-smi` after load against the dry-run's 81.96 + 2.69 GB/GPU estimate.
