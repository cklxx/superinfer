# Boot execution sheet — DeepSeek-V4.1-Flash on 8×H200

One sheet, seven steps, 195 GPU-minutes (S0.0 20 + S0 24 + M 55 + S3 96). Every command below ran here against the CPU or the stub engine before this sheet
was written; the rehearsal record is at the bottom. `$M` is the checkpoint directory, `$OUT` a run directory on the node.

Budgets: S0 24 GPU-min, M1 15, M2 20, M3 10, M7 10, S3 96. Wall clock ≈ 38 minutes on 8 cards, because M1–M7 run
concurrently on GPUs 0–3.

## S0.0 — bootstrap, before anything else (cap 20 min, no GPU-minute charge)

Three things decide whether the money buys a result. Run this first; it exits non-zero if any is missing.

```bash
pip install flashinfer-python                     # the kernel table gates attention on it (deepinfer/platform.py:228)
bash scripts/node-preflight.sh $M                 # flashinfer symbols, SM90 device, weights + tokenizer
```

- Pass rule: `NODE-PREFLIGHT: PASS`, with `flashinfer.mla` exporting `BatchMLAPagedAttentionWrapper` and
  `MLAPlanMetadata`, compute capability 9.x, and a checkpoint holding shards, `config.json` and a tokenizer file.
- Abort rule: without flashinfer the attention role keeps the plain-torch path, so every number after it describes the
  fallback, not the design. Stop and report instead of running S0–S3.
- Weights, if the pod starts empty: `hf download deepseek-ai/DeepSeek-V4.1-Flash --local-dir $M` (domestic mirror first;
  the checkpoint is hundreds of GB, so check `df -h $M` before starting).

## S0 — node acceptance (8 GPUs, cap 3 min, 24 GPU-min)

```bash
bash scripts/boot-check.sh                                   # expect: LOCAL-CHECK: PASS — 7/7
python -m superinfer.kernels.probe --platform sm90 --require-role-table --json > $OUT/probe.json
pytest -q tests/server/kernels -m "not device"               # expect: 0 failed
```

- Pass rule: `boot-check` prints `7/7`; the probe exits 0 with `--require-role-table`; no test fails.
- Abort rule: any probe row that still resolves to a plain-torch kernel means the SM90 capability did not appear; stop and
  send that row, do not spend the rest of the budget.
- Proof command: `grep -c '"role"' $OUT/probe.json` (83 role rows expected) and `tail -1 $OUT/probe.txt`.

## M1 — FP8 GEMM (GPU 0, cap 15 min, 15 GPU-min)

```bash
CUDA_VISIBLE_DEVICES=0 timeout 15m python -m superinfer.bench kernels m1 --model $M --device cuda --out $OUT/m1.jsonl > $OUT/m1.txt 2>&1
tail -1 $OUT/m1.txt      # M1: PASS|FAIL|ABORT — kernel_rms_rel_err=… (threshold 1e-2)
```

- Pass rule: `kernel_rms_rel_err ≤ 1e-2` worst case over all shapes.
- Abort rule: exit 2 (NaN/Inf) stops the session; a FAIL skips S3, because a wrong FP8 GEMM makes every output wrong.
- Proof command: `grep -c '"shape"' $OUT/m1.jsonl` equals the number of shapes in the sweep.

## M2 — attention chain (GPU 1, cap 20 min, 20 GPU-min)

```bash
CUDA_VISIBLE_DEVICES=1 timeout 20m python -m superinfer.bench kernels m2 --model $M --device cuda --out $OUT/m2.jsonl > $OUT/m2.txt 2>&1
```

- Pass rule: `max_abs_err ≤ 1e-2` against dense fp32 over the same FP8 KV.
- Abort rule: NaN, or OOM at 128K context.
- Proof command: `tail -1 $OUT/m2.txt` carries one verdict line with the metric and the threshold.

## M3 — DSA indexer (GPU 2, cap 10 min, 10 GPU-min)

```bash
CUDA_VISIBLE_DEVICES=2 timeout 10m python -m superinfer.bench kernels m3 --model $M --device cuda --out $OUT/m3.jsonl > $OUT/m3.txt 2>&1
```

- Pass rule: worst `topk_overlap ≥ 0.95` at context 8K.
- Abort rule: NaN. A FAIL still allows S3, but S3 quality is then unproven and must be reported as such.
- Proof command: `tail -1 $OUT/m3.txt`.

## M7 — low-M projections (GPU 3, cap 10 min, 10 GPU-min)

```bash
CUDA_VISIBLE_DEVICES=3 timeout 10m python -m superinfer.bench kernels m7 --model $M --device cuda --out $OUT/m7.jsonl > $OUT/m7.txt 2>&1
```

- Pass rule: `rms_rel_err ≤ 2e-2` against fp32 for M ∈ {1,2,4,8,16}.
- Abort rule: NaN/Inf. A FAIL only records the split-K/cuBLASLt policy; S3 still runs.
- Proof command: `tail -1 $OUT/m7.txt`.

## S3 — real engine, four metrics (8 GPUs, cap 12 min, 96 GPU-min)

```bash
python -m superinfer.server --engine deepinfer --model $M --ep 8 --max-model-len 4096 --max-num-seqs 4 --port 30000 --log-format json > $OUT/server.log 2>&1 &
timeout 7m sh -c 'until curl -sf --noproxy "*" localhost:30000/health; do sleep 5; done' > $OUT/health.json
python scripts/blackbox.py --url http://127.0.0.1:30000 --timeout 120 | tee $OUT/blackbox.txt
timeout 3m python -m superinfer.bench serve --url http://127.0.0.1:30000 --runs 5 --warmup 1 --out $OUT/bench.jsonl | tail -1 | tee $OUT/bench.txt
kill $(cat $OUT/server.pid) 2>/dev/null || pkill -f "superinfer.server --engine deepinfer"
```

- Pass rule: `/health` 200 within 7 min; `blackbox.py` exits 0; `bench serve` prints TTFT, p50/p95 inter-token latency,
  tokens/s, peak HBM, and the first 32 token ids.
- Abort rule: no `/health` in 7 min, or a route returns 5xx — kill the process, keep the log, stop.
- Proof command: `cat $OUT/bench.txt` and `grep -c 'OK' $OUT/blackbox.txt`.

## S4 — MPK on V4.1 (8 GPUs, cap 20 min, 20 GPU-min)

```bash
bash scripts/run-v41-mpk.sh $M            # starts --engine mpk, waits for /health, hits the routes, measures, compares
cat lab/runs/v41-mpk-*/comparison.txt     # five numbers side by side, plus the first-32-token diff
```

- Pass rule: the engine answers with tokens, and p95 inter-token latency is at most 0.80 × the DeepInfer row from S3, with
  the first 32 token ids identical. Both conditions, same node, same load.
- Abort rule: if S3 did not produce a DeepInfer row, S4 cannot be judged — run S4 anyway for the absolute numbers, then
  stop and report `comparison incomplete`, do not guess a ratio.
- What it proves: whether MPK is worth the V4.1 builder work. A fail here is a real answer, not a bug.
- Where the logs land: `lab/runs/mpk-<stamp>-<commit>/` with `run.jsonl`, `summary.json`, `comparison.txt`.
- Dry-run proof that the command is wired: `bash scripts/run-v41-mpk.sh --dry-run` prints every numeric field as
  `pending device` and exits 0 (measured here, 2026-10-25).

## What only a device can settle

1. Whether the copied Mirage runtime starts and loads the V4.1 checkpoint at all — S3 answers it.
2. Whether `flashinfer_mla_sparse` appears in the probe on H200, i.e. whether the attention role stops using plain torch — S0.
3. The real FP8 GEMM error floor versus the E4M3 expectation of ≈0.038 — M1.
4. The KV-quantisation cost `fp8_kv_max_abs_err` and 128K-context behaviour — M2.
5. The four serving numbers that decide whether MPK is worth the builder: TTFT, p50/p95 inter-token latency, tokens/s,
   peak HBM — S3.
6. Whether the engine path and `examples/offline_inference.py` agree token for token — S3, compare the 32 ids.

## Rehearsal record (this machine, no GPU, 2026-10-25)

```
STEP s0-check     exit=0    20s PASS
STEP s0-probe     exit=0     1s PASS
STEP m1           exit=0    20s PASS
STEP m2           exit=0     1s PASS
STEP m3           exit=0     2s PASS
STEP m7           exit=0     8s PASS
STEP s3-routes    exit=0     0s PASS
STEP s3-bench     exit=0     1s PASS
TOTAL 54s
REHEARSAL: PASS
```

`bash scripts/boot-rehearse.sh` reproduces this in 54 seconds and exits non-zero at the first step that breaks.

RENTAL: GO — 8xH200, 195 GPU-min, first abort at S0
