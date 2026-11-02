# Serving recipe: DeepSeek-V4.1-Flash, 4xH200 TP4, DSpark k=5, batch 1

This page describes how to serve the superinfer default stack and check that it matches our
numbers. The stack is the pinned vLLM v0.32.0 image plus a file overlay from this repo; every
superinfer path in it is on by default on SM90.

Numbers are labelled MEASURED (run and source) or MODEL (formula), following
[verification-protocol.md](verification-protocol.md). The per-change history is in
[optimization-log.md](optimization-log.md). The list of changes proposed for upstream vLLM is
in [upstream-candidates.md](upstream-candidates.md) (see [Rows](upstream-candidates.md#rows)
and [Ranking](upstream-candidates.md#ranking)).

## Results

All runs: Vast.ai 4xH200 SXM nodes with an NV18 all-to-all topology, driver 595.112.07 or
595.91.07, concurrency 1.

| Load | Stack | tok/s per user, p50 | AL | Label, source |
| --- | --- | --- | --- | --- |
| Synthetic gate | stock image | 315.2 | 3.51 | MEASURED, run 10 (2026-10-29) |
| Synthetic gate | defaults, runtime 05f649a90 | **431.6** (avg 418.6) | 3.51 | MEASURED, run 28 (2026-11-01) |
| Synthetic gate | defaults before amd #29 | 431.6 / 431.0 / 430.0 | 3.51 | MEASURED, runs 27 / 23 / 24 |
| Real agent trace | defaults, runtime 05f649a90 | **464.2** | 3.86 | MEASURED, run 29 (2026-11-02), 862 requests |
| Real sampling on cc-traces | defaults of 10-31, before amd #29 | 381.7 | 3.48 | MEASURED, run 21 |
| Synthetic gate, **4×H200 NVL** | defaults, runtime 9cecfec20 (05f649a90 + #60 + #64 off) | 368.9 (avg 359.9) | 3.51 | MEASURED, run 40 (2026-11-02); not the recipe hardware, see [Requirements](#requirements) |

How each load is defined:

- **Synthetic gate:**
    - agentx-harness 1.0.12 `profile` at concurrency 1 for 900 s, on the public dataset `semianalysisai/cc-traces-weka-062126` at revision 23f152f6;
    - DSpark k=5 with `rejection_sample_method: synthetic` and AL 3.51, i.e. InferenceX run 39960029311's setup;
    - the synthetic sampler accepts drafts whatever their content, so this load measures speed only.
- **Real agent trace:**
    - [real_load](../bench/real_load/README.md): recorded SWE-smith trajectory prefixes, not live traffic;
    - standard rejection sampling.
    - Stock vLLM was not measured on this load.
- **Real sampling on cc-traces:** the synthetic gate's load with standard rejection sampling. Its lower p50 comes from short cc-traces requests drafting badly, not from slower steps (run 15, optimization log).

Accuracy:

| Gate | Server | Accuracy | Label, source |
| --- | --- | --- | --- |
| gsm8k, 250 questions, 5-shot, T=0 | no speculation | 0.980 | MEASURED, run 23, stack fd4494dc6 |
| gsm8k, 250 questions, 5-shot, T=0 | DSpark k=5, standard rejection, concurrency 1 | 0.984 / 0.984 / 0.980 | MEASURED, run 19 |
| Long-context key retrieval, 384 items at 32K / 128K / 256K / 300K tokens | no speculation | 0.9974 (1.000 / 1.000 / 1.000 / 0.990) | MEASURED, runs 23 and 24 |
| gsm8k, 250 questions, 5-shot, T=0 | production server, runtime 9cecfec20 | 0.992 (248 / 250) | MEASURED, run 40, 4×H200 NVL |
| Long-context key retrieval, 384 items | production server, runtime 9cecfec20 | 0.9974 (383 / 384; 96 / 96 / 96 / 95) | MEASURED, run 40, 4×H200 NVL |

The first three rows were measured on branch stacks whose superinfer paths were the defaults of
their day. Run 40 is the first gate on the shipped runtime: 05f649a90 plus amd #60 and amd #64
(default-off), [report](../reports/recipe-validation-run40-2026-11-02.md).

## Requirements

- **GPUs:** 4x H200 SXM 141 GB with NVLink all-to-all (`nvidia-smi topo -m` shows NV18 between every pair).
    - Driver: ≥ 580 for the image's CUDA 13.0. Only 595.x was measured.
    - Other GPUs, UNVERIFIED:
        - **Off SM90** (e.g. B200), every superinfer switch is off, so you get stock vLLM.
        - **H100 SXM** turns the kernel paths on, but the draft-prep graph's default needs "H200" in the device name, so it stays off. Not measured.
    - **NVLink multicast (NVSwitch) is required** for the fused all-reduce + mHC (`SUPERINFER_MHC_SM90`) and for the stock FlashInfer mnnvl all-reduce.
        - **4×H200 NVL** with NVLink bridges (NV6 between every pair, no NVSwitch) has no multicast. Every server logs `symmetric memory multicast operations are not supported`, and both paths stay off. Serving is still correct.
        - MEASURED on run 40: 368.9 tok/s per user, −14.5% vs SXM. MODEL attribution:
            - up to 9.8 points from the 1785 vs 1980 MHz SM clock;
            - 2.5 points from the fused all-reduce + mHC;
            - the rest unattributed.
        - If any pair shows SYS or PHB (pairs-only NVL), the validation pack refuses the node.
- **Host:** x86_64, Docker with the NVIDIA container toolkit, internet access to Hugging Face and Docker Hub.
- **Disk:** about 600 GB free. The weights at the pinned revision used 479 GiB on a weights volume (MEASURED, run 21); the image is 9.2 GB compressed.
- **Repo access:** to build the overlay. Nodes do not need git.

## Install

Everything below runs inside the pinned image. Weights, overlay and client live under
`/workspace`.

**1. Start a container from the pinned image.**

```bash
docker run -d --name si --gpus all --ipc host --shm-size 32g --network host \
  -v /data/workspace:/workspace --entrypoint sleep \
  vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34 infinity
docker exec -it si bash
```

**2. Build the overlay on a machine with the repo** (any main commit at or after this recipe's
merge), then copy it to the node as `/workspace/si-overlay.tgz`:

```bash
bash superinfer/align/pack_overlay.sh HEAD si-overlay.tgz
git diff --name-only 05f649a90 HEAD -- vllm superinfer/kernels | grep -v '\.md$'   # must print nothing
```

The second command checks that the runtime files are the ones runs 28 and 29 measured.

**3. On the node, unpack and check the overlay.** `node_check.sh` first checks that every vLLM
and kernel-package file equals the pinned image, then overlays this repo's vLLM files, then
checks that nothing else changed. It must print `ALIGN-NODE PASS`.

<!-- recipe:overlay -->
```bash
set -e
mkdir -p /workspace/si
tar xzf /workspace/si-overlay.tgz -C /workspace/si
cd /workspace/si
bash superinfer/align/node_check.sh --overlay | tee /workspace/node_check.log
grep -q '^ALIGN-NODE PASS' /workspace/node_check.log
```

**4. Client tools and weights.** The client uses its own virtualenv with
[serving-recipe-client.txt](serving-recipe-client.txt), which is runs 27–29's client freeze.

<!-- recipe:client -->
```bash
set -e
command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv venv -q /workspace/ax --python 3.12
uv pip install -q --python /workspace/ax/bin/python -r /workspace/si/superinfer/docs/serving-recipe-client.txt
export HF_HOME=/workspace/hf HF_XET_HIGH_PERFORMANCE=1
/workspace/ax/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash \
  --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --max-workers 32
/workspace/ax/bin/hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 \
  --revision 23f152f6f0f9399a85901b89a6458def0ef16729
```

**5. Check the switches** before serving. Every line must print `True`, except
`ATTN_BACK_HALF`, which is the opt-in predecessor of `ATTN_LAYER`.

<!-- recipe:switches -->
```bash
cd /workspace && PYTHONPATH=/workspace/si python3 - <<'EOF'
import importlib
for mod, name in [
    ("vllm.models.deepseek_v41.nvidia.flashmla", "_LAYER"),
    ("vllm.models.deepseek_v41.nvidia.flashmla", "_MHC_STATS"),
    ("vllm.models.deepseek_v41.nvidia.flashmla", "_BACK_HALF"),
    ("vllm.v1.attention.backends.mla.sparse_swa", "_SHARE_MLA_PLAN"),
    ("vllm.model_executor.layers.fused_moe.experts.fused_humming_moe", "_SUPERINFER_MOE_GEMM"),
    ("vllm.models.deepseek_v41.nvidia.ops.mhc", "_MHC_SM90"),
    ("vllm.model_executor.kernels.attention.dsa.candidate_blocks", "_DECODE_TOPK"),
]:
    print(f"SWITCH {name.strip('_')}={getattr(importlib.import_module(mod), name)}")
EOF
```

## Default-on paths

[`vllm/superinfer_flags.py`](../../vllm/superinfer_flags.py) decides each switch:

- `X=1` turns it on and any other value turns it off.
- Unset, it is on for SM90. A path that needs the `superinfer` package (from `PYTHONPATH`) is off, with a log line, when the package does not import.

PR numbers: `#4xx` are cklxx/superinfer, `amd #N` are metalopscloud/superinfer.

| Env var | What it does | Built | Default-on |
| --- | --- | --- | --- |
| `SUPERINFER_ATTN_LAYER` | Attention layers without a compressor or indexer run as one launch: front half, MLA, combine, `wo_a` and `wo_b` (`superinfer/kernels/attn_layer`). Needs `superinfer`. | #448, #462 | #485 |
| `SUPERINFER_ATTN_MHC_STATS` | That launch also computes the next boundary's mHC coefficients, which otherwise run on the mHC side stream. Needs `superinfer`. | #497 | #500 |
| `SUPERINFER_SHARE_MLA_PLAN` | The KV-cache groups of one metadata build share one FlashMLA tile plan per layer type, so the planner runs once per type each step. | #435 | #485 |
| `SUPERINFER_MOE_GEMM` | Routed experts of calls with ≤ 8 tokens and ≤ 64 route slots run superinfer's kernels (W13 ring, activation, W2 ring, sum). These read Humming's packed MXFP4 weights in place; larger calls stay on Humming. Needs `superinfer`. | #460, #481 | #485 |
| `SUPERINFER_MHC_SM90` | CuTe DSL Lamport all-reduce fused with mHC, plus mHC overlap, on SM90. | #464 | #485 |
| `SUPERINFER_CANDIDATE_DECODE_TOPK` | Layer 20's decode candidate blocks use `top_k_per_row_decode`. | amd #8 | amd #29 |
| `SUPERINFER_INDEX_LOGITS_NEXT_N6` | Decode index logits at k5 (6 verify rows) in one DeepGEMM SM90 call on 2-CTA clusters (3 rows a CTA) instead of 6 flattened single-row calls; bitwise equal; top-k unchanged. Builds an extension at first start (see below). Needs `superinfer`. | amd #64 (run 38) | amd #64 (run 40) |
| `VLLM_DSPARK_POST_FORWARD_GRAPH`, `SUPERINFER_DSPARK_PREPARE_NEXT` | The DSpark post-forward graph, which also prepares the next verify step (draft-prep graph). Details below. | #439, #475 | #496 |

The draft-prep graph has its own default scope instead of the SM90 rule. It is on only when all
of these hold:

- the model is exactly `deepseek-ai/DeepSeek-V4.1-Flash` at revision 314113f8;
- TP4 on an H200;
- DSpark k=5 with probabilistic drafts and standard or synthetic rejection;
- engram CPU offload is on;
- FULL decode graphs are on.

`VLLM_DSPARK_POST_FORWARD_GRAPH=0` turns it off.

Not on by default:

- `SUPERINFER_ATTN_BACK_HALF` is an opt-in, superseded by `ATTN_LAYER`.
- `SUPERINFER_DSPARK_AB_STEPS` and `SUPERINFER_MHC_STAMPS` are diagnostics.

**First start builds the next_n = 6 index-logits extension** (`SUPERINFER_INDEX_LOGITS_NEXT_N6`, `superinfer/kernels/index_logits`).

- **Cost:** each rank compiles it once with the image's nvcc, then loads it. MEASURED in the image rootfs on the build box: 44.5 s for the build, 0.1 s for a cached load.
- **Where it goes:** the build lands in `$VLLM_CACHE_ROOT/superinfer/index_logits_next_n6-<key>`, with `VLLM_CACHE_ROOT` defaulting to `~/.cache/vllm`. The key is a hash of the kernel source, the pinned DeepGEMM headers and the torch/CUDA versions. A restart reuses the build, and any change of those inputs builds afresh.
- **Moving it:** set `SUPERINFER_INDEX_LOGITS_BUILD` to put it on a persistent volume or to reuse a prebuilt dir.
- **Failure:** a failed build or a header-pin mismatch logs `SUPERINFER_INDEX_LOGITS_NEXT_N6=1 ignored: …` and serves the flattened logits path unchanged.
- **Killed builds:** a build killed mid-way can leave a `lock` file in that dir, and the next start then waits on it. Delete that file.

## Serve

**Benchmark server.** This is InferenceX's command (synthetic acceptance), unchanged. Use it to
reproduce the synthetic gate. It is not for real traffic, because the synthetic sampler accepts
drafts whatever their content.

<!-- recipe:serve-bench -->
```bash
cd /workspace
export HF_HOME=/workspace/hf PYTHONPATH=/workspace/si
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
vllm serve deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 \
  --host 0.0.0.0 --port 8000 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
  --tensor-parallel-size 4 --language-model-only \
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}' \
  --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --safetensors-load-strategy prefetch --disable-uvicorn-access-log 2>&1 | tee /workspace/serve-bench.log
```

**Production server.** The same command with standard rejection sampling. It produces the
target model's output distribution, and the accuracy gates and the real-trace number use it.

<!-- recipe:serve-prod -->
```bash
cd /workspace
export HF_HOME=/workspace/hf PYTHONPATH=/workspace/si
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
vllm serve deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 \
  --host 0.0.0.0 --port 8000 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
  --tensor-parallel-size 4 --language-model-only \
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","enable_adaptive_verification":false}' \
  --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --safetensors-load-strategy prefetch --disable-uvicorn-access-log 2>&1 | tee /workspace/serve-prod.log
```

Startup:

- About 10 minutes cold (weight load plus kernel JIT): MEASURED 9.9 min, run 23.
- About 2.5 minutes when the caches are warm.
- The server is ready when `curl -sf localhost:8000/health` succeeds.

**Check the paths are live** once the server has served a request:

<!-- recipe:verify -->
```bash
LOG=$(ls -t /workspace/serve-*.log | head -1)
echo "MHC_SM90 log lines: $(grep -c 'Lamport all-reduce fused with mHC' "$LOG")"      # >= 1
echo "DECODE_TOPK log lines: $(grep -c 'candidate blocks via top_k_per_row_decode' "$LOG")"  # >= 1
echo "draft-prep graph: $(grep -c 'Enabled DSpark post-forward graph (auto scope=True, prepare_next=True)' "$LOG")"  # >= 1
echo "ATTN_LAYER ranks: $(grep -l attn_back_half /proc/[0-9]*/maps 2>/dev/null | wc -l)"     # 4
echo "MOE_GEMM ranks: $(grep -l superinfer_moe_gemm /proc/[0-9]*/maps 2>/dev/null | wc -l)"  # 4
echo "INDEX_LOGITS_NEXT_N6 log lines: $(grep -c 'SUPERINFER_INDEX_LOGITS_NEXT_N6: 6-row logits in use' "$LOG")"  # 4
```

The first three log lines print once per server, on the first TP rank only. The next_n = 6 line prints once on each TP rank.

## Client settings the numbers assume

- **One request at a time.** Concurrency 1 is batch 1.
- **No sampling parameters in the request.** The release ships no `generation_config.json`, so vLLM's defaults apply: temperature 1.0, top_p 1. Agentx requests carry none, and the real-trace load omits them.
- **Temperature other than 0 or 1.0:**
    - Such a request, or one with non-neutral top_p, top_k or min_p, needs logits processing, and the DSpark post-forward graph falls back to the eager path on every decode step.
    - Output is still correct, but slower: 1.7–2.4% for a temperature of 0.6 (MODEL from the run 17 pair and the run 15 step time; AL at 0.6 is unmeasured).
    - A graph variant for these requests is in progress (si-moe, `SUPERINFER_DSPARK_TEMPERATURE_GRAPH`). This recipe will be updated when it lands.
- **Accuracy gates:** greedy (temperature 0), which keeps the graph.

## Benchmark: synthetic gate

With the benchmark server ready:

<!-- recipe:bench -->
```bash
export HF_HOME=/workspace/hf
mkdir -p /workspace/bench
/workspace/ax/bin/agentx profile --url http://localhost:8000 --model deepseek-ai/DeepSeek-V4.1-Flash \
  --tokenizer deepseek-ai/DeepSeek-V4.1-Flash --concurrency 1 --benchmark-duration 900 \
  --tokenizer-trust-remote-code --server-metrics http://localhost:8000/metrics \
  --output-artifact-dir /workspace/bench/aiperf_artifacts --public-dataset semianalysis_cc_traces_weka_062126 \
  2>&1 | tee /workspace/bench/benchmark.log
/workspace/ax/bin/python -I /workspace/si/superinfer/bench/collect_aiperf.py /workspace/bench
/workspace/ax/bin/python -I -c 'import json, sys; d = json.load(open(sys.argv[1]))["output_token_throughput_per_user"]; print("SYNTHETIC-GATE tok/s/user p50=%.1f avg=%.1f" % (d["p50"], d["avg"]))' \
  /workspace/bench/aiperf_artifacts/profile_export_aiperf.json
```

How long it takes:

- The first agentx run on a machine converts the dataset before sending any request: 180–259 s (MEASURED, runs 22–24).
- The benchmark window itself is 900 s.

The server log's `SpecDecoding metrics` lines give the AL, which is 3.51 by construction here.

## Accuracy gates

Run these with the production server ready. Each prints one summary line.

<!-- recipe:gsm8k -->
```bash
mkdir -p /workspace/gates && cd /workspace/si
TMPDIR=/workspace/gates python3 -I superinfer/bench/q1_gsm8k.py run --eval tests/evals/gsm8k/gsm8k_eval.py \
  --label defaults --output /workspace/gates/gsm8k.json --max-concurrency 1
```

<!-- recipe:longctx -->
```bash
mkdir -p /workspace/gates && cd /workspace/si
TMPDIR=/workspace/gates python3 -I superinfer/bench/longctx_gate.py run --eval tests/evals/gsm8k/gsm8k_eval.py \
  --label defaults --output /workspace/gates/longctx.json
```

The two gates:

- **gsm8k:** vLLM's own 5-shot prompts and answer extraction, greedy, thinking off.
- **Long context:** key–value haystacks at 32K, 128K, 256K and 300K tokens. There are 2 haystacks per length with 48 questions each; scoring is exact match on the 8-digit value.

To compare a flag against the defaults, use `superinfer/bench/q1_gsm8k.sh` instead. It runs
off / on / off arms and gates on the off-vs-off noise; `Q1_TASK=longctx` switches it to the
long-context gate and `Q1_SPEC=1` turns on DSpark.

## Validation tolerances

A fresh node that follows this page should land within these bounds. The validation pack
applies them.

| Check | Pass | Basis |
| --- | --- | --- |
| Synthetic gate p50 | ≥ 418.6 tok/s per user, i.e. 431.6 − 3% | Same node across runs 23/24/27/28: 430.0–431.6 (MEASURED). The 3% cross-node allowance is MODEL. |
| Synthetic gate AL | 3.50–3.52 | synthetic sampler |
| gsm8k, production server | ≥ 241 / 250 correct (0.964), ≤ 2 invalid | References 245–246 / 250. Allowance of 4 questions, twice the largest off-vs-off net difference seen (2, run 21). |
| Long context, production server | ≥ 381 / 384 (0.992) overall, ≥ 94 / 96 at each length, ≤ 2 invalid | Reference 383 / 384 with 1 invalid |
| Paths live | `ALIGN-NODE PASS`; every `SWITCH` True except `BACK_HALF`; the verify block at its expected counts | — |

On **H200 NVL**, which is not the recipe hardware:

- the synthetic gate p50 is reported, not gated;
- `MHC_SM90 log lines` is 0, which is expected when the server logs the multicast-unsupported warning;
- `q1_gsm8k.sh` refuses its arms for the same reason (`mhc_all_reduce_log=0`);
- the accuracy bounds apply unchanged (run 40: 248 / 250 and 383 / 384).

## Known limits

- **Batch 1.** The kernels and the draft-prep graph are tuned for and measured at concurrency 1.
    - The MoE kernels take calls of ≤ 8 tokens: one request's verify step at k=5 is 6 tokens.
    - Larger batches fall back to Humming. Those paths are correct but not tuned here.
    - The draft-prep graph needs ≤ 16 sequences. Multi-request throughput was never measured.
- **Decode only.** Prefill and mixed prefill steps run stock vLLM paths, and TTFT is not part of any result above.
- **Temperature:** see the client settings section above.
- **Fixed model and shape.** Only DeepSeek-V4.1-Flash at revision 314113f8, TP4, DSpark k=5, and FULL decode CUDA graphs. Any other configuration silently drops the draft-prep graph (it logs a warning) or the kernel paths.
- **Synthetic speed:** the synthetic gate measures speed only; correctness comes from the accuracy gates.
- **NVLink multicast:** without NVSwitch (H200 NVL, PCIe), the fused all-reduce + mHC and FlashInfer's mnnvl all-reduce are off; see [Requirements](#requirements).
