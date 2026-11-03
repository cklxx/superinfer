# Upstream A/B claim records (verification-protocol.md)

One record per external candidate. Each is frozen before its pack runs on a GPU. A later change adds a dated addendum and keeps the old text.

## 1. vllm#64893 (DeepSeek-V4.1 specialized decode on Hopper) against our default stack — frozen 2026-11-02, before any GPU

**Candidate (SOURCE).** [vllm-project/vllm#64893](https://github.com/vllm-project/vllm/pull/64893):

- An unmerged draft by mgoin, head `382b4f475f2d8d7ad0adddae0f7a6e4f3313ed80`, Apache-2.0.
- It is stacked on #61869 (open), #57770 (merged) and #64892 (open), merged onto main `51d2a855942907366bc15ba72d76130d0fc4346b`. That is the merge base. The PR's `base` field, `e5196e295`, is only main's tip.
- 57 files, +16,048 / −397. No `.cu`, `.cpp` or CMake change. Kernels are CuTe DSL.
- Opt-in: `--additional-config '{"decode_backend":"latency_specialized"}'`.
- It requires MRV2, TP4, DSpark without adaptive verification, FULL decode graphs, FlashMLA sparse with the `fp8_ds_mla` KV cache, and DeepGEMM plus NVLink multicast. A miss raises at startup on every rank (`specialized_decode/__init__.py: unsupported()`).
- Steps of up to 192 rows on Hopper take the executor. Others take the stock layers.

**EXTERNAL claim** (PR body, not re-measured):

- H200 TP4, DSpark k5, T 0.7, `vllm bench serve` on `real_prompts.jsonl` with output 1024, AL 2.79–3.15, ABBA order.
- Median ITL at concurrency 1: **5.40 ms on, 8.76 off**. At 64K context: 5.64 / 5.65 on, 8.96 / 8.96 off.
- "Off" is the same build with the executor disabled, so it includes every stacked PR.

### What their ITL measures (SOURCE, `vllm/benchmarks/lib/endpoint_request_func.py:255–292` at the PR head)

- For each streamed SSE message that carries `choices`, the client appends the gap since the previous one to `output.itl`. The first message sets TTFT instead.
- `serve.py:661` pools all gaps, and the median is over gaps, not over requests.
- With DSpark, one engine step emits one message holding 1..k+1 tokens. So **median ITL ≈ the decode step's wall time**, plus output-processing jitter. It is not per token.
- aiperf's `inter_token_latency` is per token, ≈ step / AL. The two must not be compared directly.

**Their claim on our scale (MODEL):**

- B step ≈ 5.40–5.65 ms. Our default step is 8.13 ms (MEASURED: 3.51 / 431.6 tok/s, run 28 synthetic gate).
- If it transferred, B would be **≈ 30–34% shorter per step**. That would overturn this repo's "nothing faster demonstrated" verdicts on the step.

### Arms (one 4×H200 node, back to back after si-spec's recipe-validation pack "rv"; same weights `314113f8`, same agentx 1.0.12 load)

| Arm | Runtime | Speculation | Run | Where |
| --- | --- | --- | --- | --- |
| A1 | pinned v0.32.0 image + overlay `dc2dc82e` (main 27eea6e76 + amd #60 head c5b937fe9, local merge bf2269bfc, `pack_overlay.sh` output), global site-packages | synthetic gate spec, AL 3.51 | agentx 900 s | rv (the recipe's synthetic gate) |
| B1, B2 | private venv: the official precompiled wheel of `51d2a8559` + the PR head's `vllm/` files + humming-kernels 0.1.19; executor on | same | agentx 900 s twice, one server | gemm phase |
| A2 | the same image vllm, copied privately, + the same overlay tgz byte for byte, on PYTHONPATH | same | agentx 900 s | gemm phase |
| C | the B venv, executor off (`decode_backend` absent): their baseline | same | agentx 450 s (`--unsafe-override`) | gemm phase, last |
| A-real | as A1, amd #60 on | DSpark k5, probabilistic draft, standard rejection | gsm8k; `temp_load.py` (sha256 `122317b4`) | rv |
| B-real | as B | same | gsm8k; the same `temp_load.py` plan | gemm phase |

- **Order:** A1 (rv), then B1, B2, A2, B-real, C. That is ABBA on the synthetic gate. If the cap runs short, C is skipped first.
- **Shared settings:** the serve command is the recipe's benchmark / production server (`--max-model-len 1048576 --max-num-seqs 16 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096`, engram CPU offload, deepseek_v41 parsers). Only B adds `--additional-config '{"decode_backend":"latency_specialized"}'`.
- **Synthetic arms carry no sampling inputs (T 1.0).**
- **gsm8k:** q1_gsm8k.py run, 250 questions, 5-shot, T 0, concurrency 1.
- **Temperature load:** si-spec's `temp_load.py` default plan, unchanged: blocks of T 1.0 / 0.6 / 1.0 / 0.6 / 0.7, 25 / 50 / 25 / 50 / 50 zero-shot gsm8k prompts, seed 42, 512 max tokens, streamed.
    - Requests pair by (block, index). Block 4 is T 0.7.
    - A runs amd #60 on (the temperature graph), so A's T 0.6 / 0.7 blocks are on the graph, not the fallback.

**The metric that matches their ITL (MEASURED on our A):**

- aiperf's `inter_chunk_latency` pools the gaps between streamed chunks across requests, the same quantity as `vllm bench serve`'s median ITL.
- Run 28's synthetic gate (defaults, 431.6 tok/s): **p50 7.94 ms** over 31,523 gaps (`/data/tmp/run28/pull/final/out/e2e/aiperf_artifacts/profile_export_aiperf.json`). Per-token ITL is 2.32 ms.
- Every arm reports it beside tok/s.

### MODEL bands, frozen (synthetic gate, AL 3.51, per-user tok/s p50 ≈ 3.51 / step)

| Arm | Step ≈ chunk-gap p50 (ms) | tok/s p50 | Basis |
| --- | ---: | ---: | --- |
| A | [7.9, 8.4] | [418, 445] | MEASURED runs 23/24/27/28: 430.0–431.6 |
| C | [8.4, 10.6] | [330, 420] | Their off 8.76 ms, +0.20 ms per 64K of context (their 64K row) × our ISL p50 136K = 9.2 ms. Widened down to the stock image's step on our load (315.2 tok/s, run 10 → 11.1 ms) less the stacked mHC overlap. Widened up to 8.4. |
| B | [5.0, 7.4] | [475, 700] | Their on/off ratio, 0.616 (c1) to 0.630 (64K), widened to [0.60, 0.70], × the C band |

**Why B may not transfer (each one can move B toward A):**

- Our ISL p50 is 136K, up to about 1M. Theirs is short, or 64K.
- Their numbers use real sampling at T 0.7. The synthetic sampler gives a different accepted-token pattern, though the step kernels are the same.
- Our `max-model-len` is 1M with engram CPU offload. They ran 200K. The extra FP8 `wo_a` copy (≈ 0.36 GB per GPU) costs KV capacity, but not at batch 1.
- Their "off" is a different base (upstream main + stacked PRs), not our A.

### Rules, frozen

**Primary result: B vs A** (the gemm phase's `analyze.py` computes all of it).

- Per-arm p50: the mean of B1 and B2 against the mean of A1 and A2.
- Paired per-request ratio: the median of B / A, pairing by position (sorted by `request_start_ns`, key-checked as in [aiperf pairing](../../docs/optimization-rules.md)), B1 against A1 and B2 against A2. Report both pairs.

**Verdicts:**

- **B FASTER** if the paired median is ≥ 1.03 in both pairs and min(B1, B2) > max(A1, A2) in p50.
    - This overturns "nothing faster demonstrated" on our gate.
    - The next record attributes it (executor parts against ours) before any port or adoption.
- **TIE** if both paired medians are in (0.97, 1.03). No verdict changes.
- **A FASTER** if the paired median is ≤ 0.97 in both pairs. Their claim does not transfer to our load.
- **MIXED** in any other case, reported as such.

**INVALID** (the run counts for nothing):

- B is not on the executor: rank 0 lacks the line `DeepSeek-V4.1 specialized decode on`, or startup raised.
- B's venv `vllm/` .py files are not byte-equal to the PR head tree, or torch / flashinfer / humming differ from the lock.
- A's recipe "paths live" checks fail.
- Server-reported AL is outside 3.51 ± 0.03 on any synthetic arm.
- |A1 − A2| / mean > 2%.
- A GPU is busy at any arm's start.

**Accuracy (Q1 rule).**

- gsm8k: 250 questions, 5-shot, T 0, DSpark k5 standard rejection, concurrency 1, the recipe's command.
- Compared against rv's A gsm8k on the same node.
- B FAILS accuracy if B < A − 0.020. That is about 2 SE at 0.98 (n 250). The range seen on our stack is 0.980–0.984 (run 19).
- A B FASTER verdict without the accuracy pass is reported as **speed-only**.

**C.** Reported against the band with its relation to A. No verdict rides on C. It locates B's gain relative to their own baseline on our load.

**Temperature load.** Speed and AL only, labelled real-sampling. Per block: the paired per-request tok/s ratio median B / A. No verdict.

### Install (SOURCE, checked 2026-11-02 on CPU)

- **Wheel.** `https://wheels.vllm.ai/51d2a855942907366bc15ba72d76130d0fc4346b/vllm-0.32.1rc1.dev537+g51d2a8559-cp38-abi3-manylinux_2_28_x86_64.whl`, sha256 `5afb7e5e24863b98c910cfe11aa64b6c01876c05ba6ac19d959f8779d14b5c77`.
    - All of its `vllm/` Python files equal `git archive 51d2a8559 vllm` byte for byte. It only adds the built `.so` files, `_version.py` and the fetched third_party.
    - The PR changes no compiled source. So the B tree is this wheel with the PR head's changed `vllm/` files copied over, and the files the PR deletes removed. **No source build is needed.**
- **Dependencies.** The wheel pins torch 2.14.0 (cu130), flashinfer-python 0.7.2.post1, tokenspeed-mla 2.0.3 and humming-kernels 0.1.18. The image has torch 2.13.0+cu130.
    - So B can't share the image's site-packages. It gets a separate `uv venv` (no system site-packages) on the image's python 3.12.
    - It installs from a hashed lock, with `humming-kernels[cu13]==0.1.19` as an override (#64802 only bumps that pin), plus `flashinfer-jit-cache 0.7.2.post1+cu130`. The image ships the 0.7.0.post1 jit cache, so both arms start with prebuilt FlashInfer kernels.
    - MODEL download ≈ 5–6 GB. The global site-packages are never written.
- **Lock.** `uv pip compile --torch-backend cu130 --generate-hashes`: 198 packages. Among them torch 2.14.0+cu130, flashinfer-python 0.7.2.post1, humming-kernels 0.1.19, nvidia-cutlass-dsl 4.8.0, tokenspeed-mla 2.0.3, transformers 5.20.2, and pip `nvidia-cuda-nvcc` 13.4.92. The node installs with `--require-hashes --no-deps`.
- **Driver risk (UNVERIFIED).** B's JIT toolchain is CUDA 13.4 from pip; the image's is 13.0. Prebuilt sm_90a cubins load on any 13.x driver. PTX produced by 13.4 may not JIT on an older 595 driver. A failure shows at B's startup, and is then INVALID (reported, not retried).

### Budget (MODEL, for the gemm phase only; pair.sh adds its own)

| Step | Minutes |
| --- | ---: |
| B venv download + install + byte check (≈ 6 GB), in parallel with A2's private copy + node_check | 6–15 |
| B synthetic server startup (cold CuTe DSL compile and FlashInfer tuning, unmeasured) | 5–25 |
| B1 + B2 (2 × 900 s + client overhead) | 32 |
| A2 startup (warm caches, recipe: 2.5 min) + 900 s | 18–22 |
| B-real startup + gsm8k (250 questions at batch 1) + temperature load | 15–30 |
| C startup + 450 s | 12–20 |
| analysis | 1 |
| **Total** | **89–145** |

`phase.json`: min 70 minutes, cap 9,000 s. Each arm checks the time left before it starts and is skipped (logged) if it cannot finish.

### Not claimed

- No measurement exists.
- The EXTERNAL numbers were not re-run.
- This record does not test #64893 on its own load. C and B on our load stand in for that.

### License and attribution

- #64893 is Apache-2.0, the same as this repo's vLLM tree. It is an unmerged draft, so its code may change or never land.
- The pack downloads it at the pinned SHA. It does not vendor the code into this repo. Any later port must keep the upstream copyright headers, cite the PR and commit, and follow AGENTS.md (§1) for any upstream contribution.
- The PR body states it was generated with Claude Code.

### 2026-11-02 addendum: B fallback, executor live check, preflight (before any data)

The coordinator asked for these after the first seal. They are pack rules, fixed before any GPU run.

**B preflight.** Before any B server, the PR's own `test_hopper.py` runs on GPU 0 (≤ 900 s). It must report `19 passed`. Anything else, including all tests skipped, makes B INVALID, and the phase runs A2 only.

**Fallback when B can't run with our serve flags.**

- **Trigger:** the B synthetic server fails to start (it raises, dies, or hits the startup cap while the GPUs are idle), or it starts without the executor log line.
- **Then:**
    - **BF:** B with #64893's documented flags, agentx 900 s. The flags are `--max-model-len 200000 --max-num-seqs 64`, DSpark k5 with its default sampler (`{"method":"dspark","num_speculative_tokens":5}`), and no engram offload. The client-facing parsers stay, so agentx requests are accepted. The executor log line is required.
    - **A3:** our A runtime (same overlay) under the same FB flags, agentx 900 s.
    - B-real and C also use the FB flags. A2 is not run.
- **Load:** the same agentx cc-traces load. Requests above 200K tokens fail on both arms alike.
- **Primary metric:** chunk-gap p50, because AL is not fixed without the synthetic sampler.
    - With g = A3 / BF: g ≥ 1.03 is **FALLBACK B FASTER**, g ≤ 0.97 is **FALLBACK A FASTER**, anything else is **FALLBACK TIE**.
    - The paired per-request tok/s ratio BF / A3 and AL are reported beside it.
- **Caveat:** A3 is not our default stack. The draft-prep graph needs engram CPU offload, so it is off under FB. A fallback verdict answers "#64893 under its own flags against our kernels under the same flags", not the gate question.

**Executor live check.**

- The log line `DeepSeek-V4.1 specialized decode on` is required on every executor-on server.
- The B-real server also runs with the torch profiler idle. After the gsm8k and temperature loads, `/start_profile` wraps one 128-token decode request, then `/stop_profile`.
- `live_kernels.py` counts the traced kernels, including CUPTI records from CUDA-graph replays, whose names contain one of the PR's `@cute.kernel` classes: LowBatchMoEKernel, DenseFp8Gemm, SmallDecode, IdxLogits, IdxSelect2, QkvNorm, QRope, CombineInvRope, UnionBuild, CuPrep3.
    - **LIVE PASS:** at least one such kernel.
    - **LIVE FAIL:** kernels were traced, but none of the PR's. Then B is INVALID.
    - **LIVE NO DATA:** nothing was traced. The log line remains the gate.
- That the class names appear in the kernel names is UNVERIFIED on SM90. CuTe DSL kernels have shown up named after their class in earlier profiles (quack's RMSNorm, for example). A LIVE FAIL is therefore reported with its top kernel names, so the cause can be checked.

### 2026-11-03 addendum: run 40, gemm phase INVALID (no B data); the rerun

**Run 40** (2026-11-03, 4× H200 NVL, driver 580.178.04, NV6 between every GPU pair). The gemm sub-pack was 1470d6a9, after si-spec's rv. Pull: `/data/tmp/run40-results/out/out/gemm/`.

**Verdict INVALID: no B arm ran.**

- **Cause 1, the B install** (`b-install.log`, rc 2, and the same in prefetch): `In --require-hashes mode, all requirements must have a hash, but none were provided for: nvidia-nccl-cu13==2.30.7`.
    - The pinned image's config Env sets `UV_OVERRIDE=/etc/uv-overrides.txt`. That file holds the single line `nvidia-nccl-cu13==2.30.7`, without a hash, and uv adds overrides to every install as requirements.
    - The lock was correct: it pins that version with 2 hashes.
    - The CPU tests missed it because they ran without the image's Env (`run-in-image.sh` uses `env -i`).
    - Reproduced and fixed on CPU in the pinned rootfs with the full config Env (`/data/tmp/img/in-image-env.sh`): the error appears as on the node, and clearing every inherited `UV_*` resolves the whole lock.
    - `b_install.sh` now unsets `UV_*` and sets `UV_NO_CONFIG=1`.
- **Cause 2, the node.** H200 NVL with NV6 bridges has no NVSwitch, so no NVLink multicast.
    - #64893 requires "DeepGEMM and NVLink multicast for the fused all-reduce + mHC" (`specialized_decode/__init__.py: unsupported()`) and raises at startup without it. The fallback flags need it too, so this node could not have produced B data with any install.
    - Our MHC_SM90 path also stayed off here (0 log lines, the same in rv), which made A2 fail its paths-live check.

**A side, MEASURED, synthetic gate on this NVL node.** Labelled NVL: our MHC_SM90 was off, so this is not the SXM gate.

| Arm | tok/s p50 (avg) | chunk-gap p50 | AL | Source |
| --- | ---: | ---: | ---: | --- |
| A1 (rv's gate) | 368.9 (359.9) | 9.44 ms | 3.5 (log) | `rv/bench` |
| A2 (gemm phase) | 369.4 (361.2) | 9.44 ms | 3.510 | `gemm/a-syn/a2` |

- n 111 each. A1 and A2 differ by 0.1%.
- gsm8k on the same overlay: 248/250 = 0.992, 0 invalid (rv).

**Rerun (standalone pack, same frozen rules):**

- **SXM nodes only.** The phase refuses any node unless it has 4× `NVIDIA H200` with NV18 between every pair (rc 3, before any work).
- **A1 is measured by the phase,** so the order is A1, B1, B2, A2, B-real, then C if time remains.
- **A is main 1dff55da6** (overlay `b093a743`, #64 NEXT_N6 default-on, without #60). That is the default stack at the time of the rerun.
- **A references.** gsm8k and the temperature load for A come from run 40 above, labelled CROSS-NODE. There is no A-real arm.
- **Cap and environment:** work cap 150 min, inside a ≤ 3.3 h node. The B install is proven beforehand, from an empty cache with network only, inside the image with its Env.

### 2026-11-03 addendum: run 41, gemm phase INVALID by the old rule (a pack error); the preflight rule (before any B data)

**Run 41** (2026-11-03, Texas, 4× H200 SXM, driver 595.112.07, NV18 between every GPU pair). Standalone pack `c2cbb7c5`. Pull: `/data/tmp/run41/pull/out/out/gemm/`.

- Node check PASS.
- B install rc 0, reusing the prefetched venv: B-OVERLAY PASS, 3,674 PR-tree files byte-equal.
- A prepare and the private import both PASS.

**The B preflight reported `17 passed, 120 warnings, 2 errors`** (rc 1). The old rule needed `19 passed`, so B was graded INVALID and no B arm ran.

- **Both errors are setup errors, not test failures:** `fixture 'dist_init' not found` for the two `test_low_batch_moe_matches_the_stock_moe` cases, `[e384k6]` and `[e128k3]`.
- **The cause is our pack.** It shipped `test_hopper.py` without the conftest chain of the PR's `tests/` tree, which defines `dist_init` and `workspace_init`.
- **Why the CPU checks missed it.** They used `--collect-only`, which collects tests without resolving their fixtures. Also, on CPU the tests skip before setup.
- **This says nothing against #64893.** The other 17 PR kernel tests compiled and passed on the node.

**A side, MEASURED, synthetic gate on SXM.** Main 1dff55da6 (overlay `b093a743`), NEXT_N6 default-on.

| Arm | tok/s p50 (avg) | chunk-gap p50 | AL | n | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| A1 | 437.8 (425.0) | 7.91 ms | 3.511 | 114 | `gemm/a1-syn/a1` |
| A2 | 437.4 (421.5) | 7.92 ms | 3.511 | 116 | `gemm/a-syn/a2` |

- A1 and A2 differ by 0.1%.
- Run 28's A on SXM, before NEXT_N6, had a 7.94 ms chunk gap (MEASURED).

**The preflight rule, replacing "must report `19 passed`".** Fixed before any B data. It has three outcomes:

1. **PACK ERROR.** A collection error, a fixture error, or any error or skip without a failure. The phase stops (`GEMM PACK ERROR`, rc 2) and B is not graded. The pack is fixed, and the run repeats with the same frozen rules.
2. **B INVALID.** Any FAILED test, or a timeout at the 900 s cap. Then only A2 runs, as before.
3. **Go.** `19 passed`, with no errors and no skips.

**The rerun pack** (`ab64893-standalone-v2.tgz`, sha256 `9c7c03fc920e3d0f40826d4467fc384d97b63be2972a08e9d19272a34f031acd`). Everything else is unchanged.

- **The full tests tree.** It ships the PR head's full `tests/` tree, `git archive 382b4f475 tests`, with its conftest chain. `test_hopper.py` runs from there, with `tblib==3.1.0` (vLLM's test pin, hashed lock) on `PYTHONPATH`.
- **Fixture check on CPU.** Before the GPU preflight, `pytest --collect-only -p fixcheck` resolves every collected test's fixture closure against the registered fixtures. Any missing fixture is a PACK ERROR.
    - With the run 41 tests and the real B venv, in the image: `FIXCHECK FAIL: 19 tests, 4 missing fixtures`, which is `dist_init` and `workspace_init` for both cases.
    - With the shipped tree: `FIXCHECK PASS: 19 tests, 0 missing fixtures`.
- **Pre-rental check.** `dry/prerental_check.sh` runs in the pinned image with its config Env: the real B install from an empty cache with network only (583 s, B-OVERLAY PASS), then the fixture check. It printed PRERENTAL PASS on 2026-11-03.
- **CPU dry run from the extracted tarball** (fixture numbers, not measurements). All ten cases gave the expected verdict, and the pack's SUMS still matched afterwards.

    | Case | Verdict |
    | --- | --- |
    | standalone, faster | B FASTER |
    | tie | TIE |
    | noexec | FALLBACK TIE |
    | fallback | FALLBACK B FASTER |
    | nvl | NODE UNSUITABLE |
    | pffail (`1 failed, 18 passed`) | INVALID |
    | packerr (run 41's summary line) | PACK ERROR |
    | stocklive | INVALID (LIVE FAIL) |
    | deadline + 1,900 s | INCOMPLETE |

### 2026-11-03 addendum: runs 43 and 44 (both measured the PR head, B = 382b4f475)

**Scope.** In both runs, B is the vllm#64893 PR head 382b4f475:

- the official precompiled wheel of `51d2a8559`;
- the PR head's `vllm/` files, with B-OVERLAY PASS (3,674 PR-tree files byte-equal);
- the locked packages.

Neither run measured si/b-base, our branch with the IdxSelect2 fix (c3cc3b36b) or any lever. Data: `superinfer/reports/data/upstream-64893-run43/` and `-run44/`. Every copied file matches the run's `PULL_SHA256SUMS`. All numbers are MEASURED unless labelled. Costs are as the coordinator reported them.

**Run 43** (2026-11-03, Texas, 4× H200 SXM, driver 595.112.07, NV18 between every pair; about $23.2):

- Pack `ab64893-standalone-v2.tgz`, sha256 `9c7c03fc…31acd`, the rerun pack of the run 41 addendum. Node cap 99 min, gemm deadline 71 min.
- Node check PASS, B install PASS. Fixture check: 19 tests, 0 missing. **Preflight: 19 passed** (186.6 s).
- **A1 skipped:** 3,776 s were left, under its 5,400 s need. B2, B-real and C were skipped for time as well.
- **B1:** synthetic gate, agentx 900 s, OURS flags. The executor line was present (`executor_on_lines 1`).
    - 598.8 tok/s p50 (avg 568.4), n 140;
    - chunk-gap p50 5.80 ms, ITL p50 1.67 ms, AL 3.511.
- **A2 INVALID: the overlay was not live,** so A2 served the stock image vLLM. Its numbers describe the stock image, not A:
    - 313.9 tok/s p50 (avg 308.5), n 106, chunk-gap 11.11 ms, AL 3.512;
    - paths-live 0 of 5 (`MHC_SM90 0`, `DECODE_TOPK 0`, `DRAFT_PREP 0`, `ATTN_LAYER_RANKS 0`, `MOE_GEMM_RANKS 0`).
    - The phase's paired B1/A2 of 1.915 is therefore B against stock, not B against A.
- **Root cause** (`gemm/a-node-check.log`): the node has no `/data/tmp`.
    - `node_check.sh --overlay` hit `mktemp: failed to create file via template '/data/tmp/tmp.XXXXXXXXXX'`.
    - It went on with empty temp paths and printed `overlay:  vLLM files from 1dff55da6`, with the count missing, and then `ALIGN-NODE PASS` without overlaying anything.
    - Fixed in #74 (node_check fails when mktemp fails or the overlay count differs) and in pack v3 (each entry script runs `mkdir -p "$TMPDIR"`; A needs an overlay count, a byte compare of each file and an A live gate before any load).
- **No valid A in run 43, so no verdict under the frozen rules.** The run 41 A1, on another node with the same A stack, gives 437.8 tok/s p50 and 7.91 ms. B1 / A1(run 41) = 1.368 is **UNPAIRED and CROSS-NODE**, a lead and not a verdict.
- `result.json` quotes an A gsm8k of 0.992 as "same node (rv)". The gemm phase ran no gsm8k. B accuracy was not measured in run 43.

**Run 44** (2026-11-03, Italy, 8× H200 SXM; GPUs 0–3 only, PCI bus order; driver 595.91.07; about $58.1):

- Pack v3r5 `ab64893-v3r5.tgz`, sha256 `fc1f189e…01a2`, in `GEMM_ORDER=acc`. Gemm deadline 51 min.
- **Preflight: 19 passed** (206.5 s).
- **IdxSelect2 probe v2** (si-attn): `IDXSELECT2 HAZARD CONFIRMED`.
    - C0 passes at 100K, 372K and 1M.
    - C3 fails at all three widths. C1 fails or crashes at all three.
    - This is B's candidate cap on the boundary bin. si/b-base c3cc3b36b fixes it; that fix was not in run 44.
- **b-nsys:** B, OURS flags, standard rejection, executor on (`executor_on_lines 1`), under `nsys --cuda-graph-trace=node`. Ready after 621 s.

  | Eval | B |
  | --- | --- |
  | gsm8k 250, c8 | 0.992, 0 invalid |
  | gsm8k 250, c9 | 0.980 |
  | gsm8k 250, T 0.6, seed 42 | 0.992 |
  | longctx 384 | 0.9948, 1 invalid (32K 1.000, 131K 0.990, 262K 1.000, 307K 0.990) |

    - **Their bench** (`vllm bench serve`, real160, c1, T 0.7, 160 of 160), run after the capture with nsys still attached:
        - median ITL 5.30 ms (p90 5.44);
        - median TPOT 1.913 ms, so 1 / TPOT = 522.8 tok/s/user;
        - output throughput 433.5 tok/s;
        - AL 2.864.

    These are real sampling and a different workload. They are not comparable with run 43's synthetic B1.
    - **Capture** (one 133,174-token request, 300 iterations): 286 steps, step median 5,542.4 µs (p90 7,585.8), GPU busy median 5,320.9 µs. The PR's kernel classes were live: 482,400 of 1,169,051 kernel records.
- **A′ (a2-acc):** default stack 66a049ab3, standard rejection.
    - A live gate PASS: MHC_SM90 1, DECODE_TOPK 1, ATTN_LAYER_RANKS 4, MOE_GEMM_RANKS 4.
    - gsm8k c8 0.980, 0 invalid.
    - **Partial:** its longctx was skipped (557 s left < 600).
- **Skipped for time:** a-nsys (1,302 s < 1,500), b-on1, b-off and b-on2. So run 44 has no A speed number and no B on/off.
- **Gates.** The phase printed `NO DATA`: its gate needs a-nsys, and v3r5 has no branch for "A′ present, A missing". Graded by hand with the same `q1_gsm8k.py gate`, using run 40's A (NVL node, the same 250 questions) as `off_a`. This is cross-run and unpaired. Output: `-run44/cpath/gates.txt`.

  | Gate (A run 40, A′ run 44, B) | Result |
  | --- | --- |
  | gsm8k c8 | PASS: A40 0.992, A′ 0.980, B 0.992. Floor 3; B vs A40 net 0 / 0 flips; vs A′ +3 / 3; the −13 mutant is caught |
  | gsm8k c9 | PASS: vs A40 net −3 / 3 flips, vs A′ 0 / 2 |
  | gsm8k T 0.6 | PASS, against the T 0 A and A′ (report-only) |
  | longctx | no A′, so no floor. B 0.9948 vs A40 0.9974: net −1, 1 flip, within 2√1. Weaker evidence |

- **B critical path** (`-run44/cpath/`).
    - Method: `cpath_ts.py`, a chain built from timestamps. Its predecessors are the previous kernel on the same stream plus the latest-ending kernel on another stream that ended by start + 96 ns.
    - Validated against run 27's topology chain: big classes within 1.5% of the span.
    - Target-verify graph: 798 kernels, 299 replays, span median 4,503.9 µs. Chain credit per replay:
        - MoE LowBatchMoE 1,501.5;
        - DenseFp8Gemm 829.8;
        - Lamport mHC AR 503.5;
        - SmallDecode 316.1;
        - IdxSelect2 237.2;
        - IdxLogits 183.5;
        - CombineInvRope 178.4.

  Full tables: `b44-target.md` / `.csv`; the drafter graph: `b44-postfwd.md`.

**Not claimed.**

- No B-vs-A verdict from either run. Run 43's A2 was not live, and run 44 had no A speed arm.
- No claim about si/b-base or any lever. They are measured in pack v4.
