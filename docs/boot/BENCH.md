# Worker brief — BOOT-BENCH: one command for the four metrics, and the M1/M2/M3/M7 harnesses

Branch `boot-bench`, cut from `main` at `b194c8c`. Read `docs/boot/common.md` first, then `docs/okr.md` O7
(the fixed load and the four numbers), `docs/reviews/sm90-gaps.md` rows M1, M2, M3, M7 (what each
measures, GPU-minutes), `examples/benchmark.py` and `examples/offline_inference.py` (reuse what fits),
`docs/openapi.yaml` (`/generate` and `/v1/completions` SSE), and the real config in
`tests/server/models/checkpoints/deepseek_v4_1/config.json`.

## 1. `python -m superinfer.bench serve --url URL [--route generate|completions] [--input-len 2048]
##    [--output-len 256] [--runs 5] [--warmup 1] [--out FILE.jsonl]`

The O7 fixed load: 1 request at a time, batch 1, greedy (temperature 0), `ignore_eos`, exact output
length, no prefix reuse, no speculation flags. Prompt = deterministic token ids (`/generate` takes
`input_ids`), seeded. Over SSE, per run record: TTFT (request send → first token chunk), inter-token
intervals, p50/p95 of those intervals, and decode tok/s = (output tokens − 1) / (last − first token time).
Also record the request id from the response header, the server's `/server_info` (engine, model, parallel),
git HEAD and UTC time. Print one JSON line per run and a final summary line:
`BENCH: ttft_ms=<median> p50_ms=<median> p95_ms=<median> tok_s=<median> runs=<n> output_tokens=<k>`.
Exit non-zero if any run returns fewer than `--output-len` tokens or errors. Tests: run it against a
stub server (TestClient transport or a real subprocess) and check the metric arithmetic on synthetic
timestamps (pure function, unit-tested).

## 2. `python -m superinfer.bench kernels {m1,m2,m3,m7} --model DIR [--device cuda|cpu] [--out FILE.jsonl]`

Each step derives its shapes from `DIR/config.json` (pure function, unit-tested against the real
config: name every N, K, head count, head dim, top-k you derive and the config key it comes from),
runs a reference and a candidate, and prints one JSON line per case plus
`M<k>: PASS|FAIL|ABORT — <acceptance metric>=<value> (threshold <t>) <minutes> min`.

- m1: dense and expert GEMM shapes, M ∈ {1,8,32,128,512}. Reference BF16 matmul; candidate
  FP8 with FP32 1×128 activation / 128×128 weight scales (`deep_gemm.fp8_gemm_nt` on cuda; on cpu a
  torch emulation using the repo's own SM90 quantization helpers in `deepinfer/hugging_face/weights.py`).
  Record max abs / RMS relative error and time. Acceptance: RMS relative error ≤ 2e-2. Abort: NaN/Inf.
- m2: attention chain with V4.1 head count/dim/top-k from config, B ∈ {1,32}, context ∈ {8K,128K}
  (cpu: 1K only). Reference: dense masked attention in fp32; candidate: the production fallback
  `torch_sparse_attention` path in deepinfer. Acceptance: max abs error ≤ 1e-2 after BF16. Abort: NaN.
- m3: indexer: FP8 non-MX vs BF16 reference logits and top-k overlap at context 8K, B ∈ {1,32}.
  Acceptance: mean top-k set overlap ≥ 0.95 (record it; the integrated-model NLL part is done through
  `bench serve` + the eval harness by the lead's plan, not here).
- m7: low-M dense projections M ∈ {1,2,4,8,16}; record latency per shape and reduction error vs fp32.
  Acceptance: error ≤ 2e-2; latency is recorded, not gated.

On cuda, each step refuses to start unless `torch.cuda.get_device_capability() == (9, 0)`, unless
`--allow-arch` is given (so SM89 runs are labelled, never mistaken for H200). Import torch and native
packages lazily inside the subcommand, so `import superinfer.bench` stays torch-free (the gate imports
every module). The cpu path must run under `$TORCH_PY` in < 60 s total; test it there
(`pytest.importorskip("torch")`).

Thresholds above are the lead's initial acceptance numbers; put them in one table at the top of the
module so the boot plan can cite them.

## Owned paths

`superinfer/bench/` (new package: `__init__.py`, `__main__.py`, `serve.py`, `kernels.py`, `shapes.py`),
`tests/server/bench/` (new).

## Acceptance

Gate green; `$TORCH_PY -m pytest -p no:cacheprovider -q tests/server/bench` green with no skips;
paste a real `bench serve` run against the stub and a real `bench kernels m1 --device cpu` run.
Report: `docs/reports/boot-BENCH.md`.
