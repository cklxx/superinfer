# Serving recipe: DeepSeek-V4.1-Flash, 4xH200 TP4, DSpark k=5, batch 1

This page describes how to serve the superinfer stack of branch `si/b-base` and check that it
matches our numbers. That stack is vllm#64893's latency-specialized decode (PR head 382b4f475,
`--additional-config '{"decode_backend":"latency_specialized"}'`) on its merge-base wheel
51d2a8559, in a venv inside the pinned image, plus a file overlay from this repo. The superinfer
switches of the v0.32.0 stack are ported, and stand down where the executor runs
([b-base.md](b-base.md#ported-from-main-1dff55da6)); the Results rows before run 43 are that
older stack, kept as history.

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
| Synthetic gate | **vllm#64893 executor on** (B1, the `si/b-base` runtime) | **598.8**, chunk gap p50 5.80 ms | 3.51 | MEASURED, run 43 (2026-11-03) `gemm/summary.txt`; accuracy pending run 44 |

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
        - **Off SM90** the latency-specialized executor has no Hopper path; not measured.
    - **NVLink multicast (NVSwitch) is required.** vllm#64893's executor needs it for its fused all-reduce + mHC and **refuses to start without it** (`decode_backend=latency_specialized needs …`, `specialized_decode/__init__.py:171-203`); it also needs TP4 without expert parallelism and FULL decode graphs.
        - **4×H200 NVL** with NVLink bridges (NV6 between every pair, no NVSwitch) has no multicast, so this stack does not start there. The rows below are the older v0.32.0 stack, which did.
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

**2. Build the overlay on a machine with the repo** (any `si/b-base` commit, or a lever branch
off it), then copy it to the node as `/workspace/si-overlay.tgz`:

```bash
bash superinfer/align/check_tree.sh HEAD        # ALIGN-TREE PASS: built on the vllm#64893 import
bash superinfer/align/pack_overlay.sh HEAD si-overlay.tgz
```

**3. On the node, build the runtime venv, then overlay and check it.**

- `runtime_venv.sh` installs the 51d2a8559 wheel (sha256 checked) and
  [`runtime.lock.txt`](../align/runtime.lock.txt) with `--require-hashes` into
  `/workspace/b-venv`. It needs network but no GPU, and takes the image's python.
- `node_check.sh` first checks that every pinned package is installed at its pinned version
  and still matches its wheel RECORD. It then overlays this branch's `vllm/` files, and checks
  that every file of the branch's `vllm/` tree is byte-identical in the venv. It must print
  `ALIGN-NODE PASS`.

<!-- recipe:overlay -->
```bash
set -e
mkdir -p /workspace/si
tar xzf /workspace/si-overlay.tgz -C /workspace/si
cd /workspace/si
bash superinfer/align/runtime_venv.sh /workspace/b-venv | tail -1
VENV_PY=/workspace/b-venv/bin/python bash superinfer/align/node_check.sh --overlay | tee /workspace/node_check.log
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

## What runs by default

- **Decode.** With `--additional-config '{"decode_backend":"latency_specialized"}'`, vllm#64893's
  executor runs every FULL-graph pure-decode step of up to 192 rows, plus its draft-model steps.
    - Unsupported setups raise at startup instead of falling back.
    - Other steps run stock: prefill, eager steps, and batches above the largest FULL graph. With
    capture size 64, that is 11–16 requests; see [b-base.md](b-base.md#limits).
- **Superinfer switches:** `X=1` turns one on and any other value off, and unset means on for
  SM90. With `decode_backend=latency_specialized` the ones that would act in an executor step
  stand down (log line `<X> stands down for the specialized decode`); `X=1` keeps one on.
  [b-base.md](b-base.md#ported-from-main-1dff55da6) lists each switch.

## Serve

**Benchmark server.** This is InferenceX's command (synthetic acceptance) plus the decode backend. Use it to
reproduce the synthetic gate. It is not for real traffic, because the synthetic sampler accepts
drafts whatever their content.

<!-- recipe:serve-bench -->
```bash
cd /workspace
export HF_HOME=/workspace/hf PYTHONPATH=/workspace/si
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
/workspace/b-venv/bin/vllm serve deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 \
  --host 0.0.0.0 --port 8000 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
  --tensor-parallel-size 4 --language-model-only \
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}' \
  --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
  --additional-config '{"decode_backend":"latency_specialized"}' 2>&1 | tee /workspace/serve-bench.log
```

**Production server.** The same command with standard rejection sampling. It produces the
target model's output distribution, and the accuracy gates and the real-trace number use it.

<!-- recipe:serve-prod -->
```bash
cd /workspace
export HF_HOME=/workspace/hf PYTHONPATH=/workspace/si
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1
/workspace/b-venv/bin/vllm serve deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 \
  --host 0.0.0.0 --port 8000 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
  --tensor-parallel-size 4 --language-model-only \
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","enable_adaptive_verification":false}' \
  --max-model-len 1048576 --max-cudagraph-capture-size 64 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --safetensors-load-strategy prefetch --disable-uvicorn-access-log \
  --additional-config '{"decode_backend":"latency_specialized"}' 2>&1 | tee /workspace/serve-prod.log
```

Startup:

- MEASURED 7.6 min from launch to ready on run 43 (B1, 2026-11-03: 00:10:36 → 00:18:11 in
  `gemm/b-syn/serve.log`), including the CuTe DSL warm-up compiles.
- The older stack took 9.9 min cold (run 23) and about 2.5 min warm.
- The server is ready when `curl -sf localhost:8000/health` succeeds.

**Check the executor is live** once the server has started:

<!-- recipe:verify -->
```bash
LOG=$(ls -t /workspace/serve-*.log | head -1)
echo "executor log lines: $(grep -c 'specialized decode on, for FULL-graph decode steps of up to 192 rows' "$LOG")"  # >= 1
echo "low-batch MoE log lines: $(grep -c 'low-batch MoE on 43 of 43 layers' "$LOG")"  # >= 1
```

Both lines print once per server, on the first TP rank (MEASURED run 43: 1 each).

## Client settings the numbers assume

- **One request at a time.** Concurrency 1 is batch 1.
- **No sampling parameters in the request.** The release ships no `generation_config.json`, so vLLM's defaults apply: temperature 1.0, top_p 1. Agentx requests carry none, and the real-trace load omits them.
- **Temperature other than 0 or 1.0:**
    - Such a request, or one with non-neutral top_p, top_k, min_p or logprobs, needs logits processing. vllm#64893's post-forward graph then runs eagerly (`v1/worker/gpu/post_forward_cudagraph.py:264-265`); the decode executor itself still runs.
    - Output is still correct, but slower. On the older stack this cost 1.7–2.4% at T=0.6 (MODEL, run 17 pair and run 15 step time); on this stack it is UNMEASURED.
    - Porting our captured temperature variant (#60) onto that graph is lever 1 of `superinfer/docs/b-base.md`.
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
long-context gate and `Q1_SPEC=1` turns on DSpark. It needs `VENV_PY=/workspace/b-venv/bin/python`,
checks every arm logs the executor line, and `Q1_EXECUTOR=0` runs every arm on stock decode instead.

## Validation tolerances

A fresh node that follows this page should land within these bounds. The validation pack
applies them.

| Check | Pass | Basis |
| --- | --- | --- |
| Synthetic gate p50 | ≥ 580.8 tok/s per user, i.e. 598.8 − 3% (PROVISIONAL: one run) | Run 43 B1, 598.8 (MEASURED, one run). The 3% cross-node allowance is MODEL. |
| Synthetic gate AL | 3.50–3.52 | synthetic sampler |
| gsm8k, production server | ≥ 241 / 250 correct (0.964), ≤ 2 invalid | Older-stack references 245–248 / 250. Allowance of 4 questions, twice the largest off-vs-off net difference seen (2, run 21). Run 44 grades this stack. |
| Long context, production server | ≥ 381 / 384 (0.992) overall, ≥ 94 / 96 at each length, ≤ 2 invalid | Older-stack reference 383 / 384 with 1 invalid; run 44 grades this stack |
| Paths live | `ALIGN-NODE PASS`; the verify block at its expected counts | — |

**H200 NVL** (no multicast) is not supported: the server refuses to start (see [Requirements](#requirements)).

## Known limits

- **Batch.** The executor runs FULL-graph decode steps of up to 192 rows. With
  `--max-cudagraph-capture-size 64`, 11–16 requests have no FULL graph and run eagerly on stock
  kernels without a log. Inside the executor, some stages have smaller row caps. Details are in
  [b-base.md](b-base.md#limits).
- **Long context.** The fused indexer's candidate select keeps at most 1024 entries in its
  boundary bin, and has no refinement pass. This matters above 16K context with ≤ 8 requests,
  and depends on the data. It is UNTESTED past the PR's 40K test. See
  `superinfer/docs/b-base.md#limits`.
- **Decode only.** Prefill and mixed prefill steps run stock vLLM paths, and TTFT is not part of any result above.
- **Temperature:** see the client settings section above.
- **Fixed model and shape.** Only DeepSeek-V4.1-Flash at revision 314113f8, TP4 without expert parallelism, DSpark k=5, and FULL decode CUDA graphs. Unsupported configurations raise at startup.
- **Synthetic speed:** the synthetic gate measures speed only; correctness comes from the accuracy gates.
