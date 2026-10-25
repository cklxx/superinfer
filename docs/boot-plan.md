# 8×H200 boot plan — one node, one session, ≤ 3 GPU-hours

Target: DeepSeek-V4.1-Flash-1017 (revision `1bae0e1088993b9b82de08f59de5be5a34e42170`) on one 8×H200
(SM90, 141 GB HBM each, NVLink) node. GLM-5.3 and Kimi-K3 are **not** served in this session: GLM has no
runtime factory, and Kimi does not fit on H200 with this engine (see `docs/readiness-to-boot.md`).

Everything below is a command that exists in the repo at the commit this plan is merged in, and was run
on this machine (no GPU) except where marked **node-only**. Nobody writes a benchmark at the console.

## Budget

GPU-minutes = GPUs allocated to a step × the step's wall-clock cap, the convention of
`docs/reviews/sm90-gaps.md` (M1–M7). Every step is wrapped in `timeout <cap>`, so a step cannot overrun.

| Step | What | GPUs | Cap (min) | GPU-min |
|---|---|---:|---:|---:|
| S0 | node acceptance, dry-run, probe gate, DeepEP Engram + EP tests | 8 | 3 | 24 |
| M1 | FP8 1×128 / 128×128 GEMM shapes, M ∈ {1,8,32,128,512} | 1 | 15 | 15 |
| M2 | attention chain (SM90 `torch_sparse_attention` fallback) | 1 | 20 | 20 |
| M3 | indexer FP8 non-MX vs BF16 logits, top-k overlap (kernel isolation) | 1 | 10 | 10 |
| M7 | low-M dense projections, M ∈ {1,2,4,8,16} | 1 | 10 | 10 |
| S3 | real engine: load, 8 routes, four metrics, memory, shutdown | 8 | 12 | 96 |
| **Total** | | | | **175** |

175 GPU-min = 2.92 GPU-hours ≤ 3. M1, M2, M3 and M7 run concurrently on GPUs 0–3 (wall 20 min).
Session wall clock ≈ S0 3 + M 20 + S3 12 + rollback 3 = **38 min**. The node is billed whole, so the
**rental cost is 8 × 38 min ≈ 5.1 node-GPU-hours**; GPUs 4–7 idle during M1–M7 are billed but do no work.
How the caps were set: M1/M2/M3-kernel/M7 are the per-step allocations of `docs/reviews/sm90-gaps.md`
(rows M1, M2, M3 kernel isolation, M7). S0 and S3 are this plan's estimates: S0 is two DeepEP tests
including first-run DeepJIT compilation plus three CPU commands. S3 is a ≤ 7 min load (≈ 520 GB of
FP4/FP8 safetensors from local NVMe, FP4 → FP8 dequant on load, graph capture), plus 1 min of routes, 2 min
of benchmark and 2 min of memory snapshot and shutdown.

**Deferred to session 2 (not in this budget):** M3's integrated-quality half (8 × 15 = 120 GPU-min:
decode NLL of the converted model vs the SM100 golden in `tests/models/offline_decode_ppl.json`) and
O0 criterion 3 (serving path token-identical to `examples/offline_inference.py`). Each needs its own
8-GPU model load and does not fit next to S3. M4–M6 and M8 are out of scope.

## Before the node is rented (0 GPU-min)

Run on any machine. Do not rent until P1 prints `LOCAL-CHECK: PASS` and the `RENTAL:` line of
`docs/readiness-to-boot.md` approves.

```bash
# P1 — local preflight, one exit code
scripts/boot-check.sh                       # must end: LOCAL-CHECK: PASS — 7/7 checks passed

# P2 — node image (CPU-only build; DeepEP compiles its GPU kernels at runtime via DeepJIT)
#   CUDA toolkit ≥ 13.1 + host compiler at runtime (DeepEP requirement), driver for CUDA 13.2,
#   torch==2.13.0+cu132 (requirements-nvidia.txt), nvidia-nccl-cu13==2.32.3 (build.sh; DeepEP Engram
#   needs ncclGinOptFlagsWarpGet), then:
DEEPINFER_ACCELERATOR=nvidia ./build.sh     # vendor wheels into build/nvidia-x86_64/vendor-wheels

# P3 — weights on the node's local NVMe, staged before GPU time
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir /data/models/DeepSeek-V4.1-Flash-1017
sha256sum /data/models/DeepSeek-V4.1-Flash-1017/config.json
#   must equal 8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
#   (tests/server/models/checkpoints/README.md)
```

Every step below runs from the repo root on the node with:

```bash
export M=/data/models/DeepSeek-V4.1-Flash-1017
export OUT=/data/boot/$(date -u +%Y%m%dT%H%MZ); mkdir -p $OUT
git rev-parse HEAD > $OUT/head.txt
```

## S0 — node acceptance (8 GPUs, cap 3 min, 24 GPU-min) — node-only

```bash
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv | tee $OUT/gpus.csv
nvidia-smi topo -m | tee $OUT/topo.txt
python -c "import torch; print(torch.__version__, torch.cuda.nccl.version())" | tee $OUT/versions.txt
free -g | tee $OUT/host-mem.txt
python -m superinfer.server --engine deepinfer --dry-run --model $M --ep 8 | tee $OUT/dry-run.txt
python -m superinfer.kernels.probe > $OUT/probe.jsonl
python scripts/probe_gate.py --model $M --ep 8 --probe-jsonl $OUT/probe.jsonl | tee $OUT/probe-gate.txt
timeout 2m python vendor/DeepEP/tests/engram/test_engram.py --num-processes 8 --use-fp8 \
  --use-cpu-rdma-storage | tee $OUT/deepep-engram.txt
```

| Pass | Abort (stop the session, go to Rollback) |
|---|---|
| 8 rows `NVIDIA H200`, compute_cap `9.0`, ≈ 143771 MiB | any other GPU, count or capability |
| `topo`: NVLink (`NV18`) between every GPU pair | any `PHB`/`SYS` pair (EP8 timings would be invalid) |
| torch `2.13.0+cu132`, NCCL ≥ `(2, 32, 3)` | older NCCL: Engram fetch has no `ncclGinOptFlagsWarpGet` |
| host `free` ≥ 256 GB available | less: the 196.6 GB Engram tables live in pinned host memory (`deepseek.py:476`) |
| dry-run exit 0, `MEMORY: fits`, `MISSING: none` | exit 1 or 2: the printed MISSING line is the fix list |
| `PROBE-GATE: PASS` (WARN rows allowed: they run on the named fallback) | `PROBE-GATE: FAIL` |
| DeepEP Engram test exits 0 (it checks fetched data and scales byte-exactly) | any non-zero exit: SM90 Engram fetch is broken, the model cannot run |

Write down: all files in `$OUT`; the WARN lines of the probe gate (they decide which fallbacks S3 measures).

## M1, M2, M3, M7 — kernels (GPUs 0–3, concurrently) — node-only

```bash
CUDA_VISIBLE_DEVICES=0 timeout 15m python -m superinfer.bench kernels m1 --model $M --device cuda --out $OUT/m1.jsonl > $OUT/m1.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 timeout 20m python -m superinfer.bench kernels m2 --model $M --device cuda --out $OUT/m2.jsonl > $OUT/m2.txt 2>&1 &
CUDA_VISIBLE_DEVICES=2 timeout 10m python -m superinfer.bench kernels m3 --model $M --device cuda --out $OUT/m3.jsonl > $OUT/m3.txt 2>&1 &
CUDA_VISIBLE_DEVICES=3 timeout 10m python -m superinfer.bench kernels m7 --model $M --device cuda --out $OUT/m7.jsonl > $OUT/m7.txt 2>&1 &
wait; tail -n1 $OUT/m1.txt $OUT/m2.txt $OUT/m3.txt $OUT/m7.txt
```

Each prints exactly one verdict line, `M<k>: PASS|FAIL|ABORT — <metric>=<value> (threshold <t>) <min> min [sm90]`,
and exits 0 PASS, 1 FAIL, 2 ABORT (NaN/Inf), 3 refused (not SM90). Thresholds are the table at the top of
`superinfer/bench/kernels.py`. Evaluate in order:

| Step | Acceptance | Abort condition | If it fails | Write down |
|---|---|---|---|---|
| M1 | `kernel_rms_rel_err` ≤ 1e-2, worst case over all shapes (FP8 kernel vs fp32 math on the same FP8 operands and scales) | numerical: NaN/Inf (exit 2); OOM or launch error (non-zero exit, Traceback) | **skip S3**: a wrong FP8 GEMM makes every model output wrong | per-shape `rms_rel_err` vs BF16 (expected ≈ 0.038, the E4M3 floor), times, kernel names |
| M2 | `max_abs_err` ≤ 1e-2 vs dense fp32 attention over the same FP8 KV | numerical: NaN; OOM at 128K context | **skip S3** | `fp8_kv_max_abs_err` (KV quantization cost, input to D-15), latency per (B, context) |
| M3 | worst `topk_overlap` ≥ 0.95, FP8 non-MX vs BF16 logits, context 8K | numerical: NaN | run S3 but mark its quality unproven | overlap per batch, score + top-k time |
| M7 | `rms_rel_err` ≤ 2e-2 vs fp32 | numerical: NaN/Inf | run S3; record only | latency per M (selects a split-K/cuBLASLt policy later) |

Exit code 3 on any step means the device is not SM90: abort the session.

## S3 — real engine, four metrics (8 GPUs, cap 12 min, 96 GPU-min) — node-only

```bash
python -m superinfer.server --engine deepinfer --model $M --ep 8 --max-model-len 4096 --max-num-seqs 4 \
  --port 30000 --log-format json > $OUT/server.log 2>&1 &
echo $! > $OUT/server.pid
timeout 7m sh -c 'until curl -sf --noproxy "*" localhost:30000/health; do sleep 5; done' > $OUT/health.json
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv | tee $OUT/mem-after-load.csv
python scripts/blackbox.py --url http://127.0.0.1:30000 --timeout 120 | tee $OUT/blackbox.txt
timeout 3m python -m superinfer.bench serve --url http://127.0.0.1:30000 --runs 5 --warmup 1 \
  --out $OUT/bench.jsonl | tail -n1 | tee $OUT/bench.txt
nvidia-smi --query-gpu=index,memory.used --format=csv | tee $OUT/mem-after-bench.csv
kill $(cat $OUT/server.pid); timeout 1m sh -c 'while kill -0 $(cat '$OUT'/server.pid) 2>/dev/null; do sleep 1; done'
```

**The single benchmark command** is `python -m superinfer.bench serve --url URL --runs 5 --warmup 1`.
It is the O7 fixed load: one request at a time, batch 1, greedy, `ignore_eos`, input 2048 tokens,
output 256 tokens, no prefix reuse, no speculation flags. One JSON line per run goes to `--out`, and the
final line is the four metrics:

    BENCH: ttft_ms=<median> p50_ms=<median> p95_ms=<median> tok_s=<median> runs=5 output_tokens=256

| Pass | Abort condition |
|---|---|
| `/health` 200 within 7 min | **load/capture**: not ready in 7 min, or `server.log` contains `CUDA graph`/`capture` errors, `Traceback`, or the process exits |
| every GPU `memory.used` ≤ 0.85 × 141 GB; record the gap to the dry-run estimate (weights 81.96 + KV 2.69 GB/GPU) | **OOM**: `CUDA out of memory` in `server.log`; stop and re-cost with the dry-run breakdown before any re-run |
| `blackbox: 14 passed, 0 failed` (all 8 routes on the real engine, bodies validated against `docs/openapi.yaml`) | any FAIL: the contract is wrong on the real engine; record the failing case, continue to the benchmark |
| `BENCH:` line present, exit 0, `output_tokens=256` in every run | **numerical**: a run returns fewer than 256 tokens or the engine errors (exit ≠ 0); any NaN logprob in `bench.jsonl` |

Write down: `bench.txt` (the four numbers), `bench.jsonl`, both memory snapshots, `server.log`,
`blackbox.txt`. These four numbers are the O0 criterion 4 baseline. There is no performance threshold
this session: no H200 number exists yet to compare against.

## Rollback — tear down, keep, prove clean (≈ 3 min, no GPU work)

```bash
pkill -f 'superinfer.server|superinfer.bench|offline_inference.py' || true
tar czf /tmp/boot-results.tgz -C $(dirname $OUT) $(basename $OUT) && scp /tmp/boot-results.tgz <workstation>:
rm -rf "$M" ~/.cache/huggingface/token
MODEL_DIR=$M scripts/node-clean-check.sh    # must end: NODE: CLEAN (exit 0) before the node is released
```

- **Tear down:** every server, bench and offline process. The Engram host tables and GPU memory go with
  them. Delete the model weights and the Hugging Face token.
- **Keep (copy off the node first):** the whole `$OUT` directory and `head.txt` (the commit that ran).
  Results go into `docs/okr.md` O3/O7 and `deepinfer/kernels.toml` status cells in the next commit.
  Optionally keep the DeepJIT/DeepGEMM kernel cache tarball for session 2.
- **Prove clean:** `scripts/node-clean-check.sh` checks for no superinfer/deepinfer processes, no GPU
  compute process, every GPU ≤ 1024 MiB used, no superinfer/deepinfer/nccl/torch segments in `/dev/shm`,
  no HF token, and the weights directory gone. It exits 0 only on `NODE: CLEAN`. Do not release the node on
  `NODE: DIRTY`: fix the named check and re-run.
