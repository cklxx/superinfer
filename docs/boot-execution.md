# Boot execution sheet — DeepSeek-V4.1-Flash on MPK (purpose: run on MPK and optimise it)

The rental has one purpose: produce MPK numbers for V4.1. DeepInfer-only steps (the old S0/M1–M7/S3 sheet) are not
part of it. The previous version of this sheet is in git history at `6ffaaf4`. The path is four steps, in this order. A
step runs only if the step before it passed. Two separate rentals are involved:

| Rental | Node | Steps | GPU-min (caps) | Disk |
|---|---|---|---|---|
| R1 smoke | 1×H200 | A on 1 card, B | ≈ 2 for B (plus A's setup wall time, see Cost) | 4 MB synthetic checkpoint |
| R2 full | 8×H200 | A on 8 cards, C, D | 192 by caps (owner's figure 195), of which 96 serving | 510.29 GB checkpoint |

`$W` is a clean checkout of the branch the lead names, `$PY=$W/.venv/bin/python` (CUDA torch), and
`$OUT=/data/boot/mpk-$(date -u +%Y%m%dT%H%MZ)`.

## Readiness today (lead3, 2026-10-26)

| # | Blocker | file:line | Blocks |
|---|---|---|---|
| 1 | `MirageRuntime` ends in `NotImplementedError("... PersistentKernel wiring of a fully resolved V4.1 plan needs a device session")`; worker MPKWIRE is writing `wire.py` on `mpk-wire` | `superinfer/mpk/builders/bind.py:174` | B, C, D |
| 2 | ops with no SM90 task. The bind refuses them before the wiring point: 24 of 85 ops in the 4-layer smoke plan and 276 of 841 in the full plan, in 7 kinds (attend_split, attend_merge, attn_inverse_rope, router_topk, moe_combine, index_logits, index_topk) | `superinfer/mpk/builders/bind.py:166-171` | B, C, D |
| 3 | the real checkpoint is FP8 (32×32 UE8M0 blocks) with FP4 experts; every plan task is BF16, so `map_parameters` raises `DtypeMismatchError` | `superinfer/mpk/builders/weights.py:269` | C, D |
| 4 | `--engine mpk` drives one device; any `--ep`/`--dp` other than 1 is refused | `superinfer/server/launch.py:161` | C, D |
| 5 | the BF16 plan is 1102.93 GB against a refusal threshold of 0.85 × 141 = 119.85 GB; an 8-way split would still be 137.87 GB per card | `superinfer/mpk/builders/bind.py:162-165` | C, D |

A, B and C below are written for the state after blockers 1–2 are gone (B) and after 3–5 are gone (C, D). They
must not be run before that: each blocked step would only print its refusal line, and that line is already known
from the CPU.

## A — node preflight (cap 20 min wall; GPU idle except the last 10 s)

```bash
bash scripts/node-preflight.sh $M                    # R2; on R1 the checkpoint row is expected to FAIL (no $M yet)
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv | tee $OUT/gpus.csv
# native Mirage core, docs/mpk-v41-run.md §2 (≈ 15 min): clone mirage @ 63af900, build, copy into superinfer/mpk/runtime/_native
$PY -c "from superinfer.mpk.builders.bind import _mirage_unavailable as u; from superinfer.mpk.runtime import RUNTIME_ROOT as r; from pathlib import Path; print(u(Path(r)) or 'mirage OK')" | tee $OUT/mirage.txt
git status --porcelain | tee $OUT/dirty.txt          # must be empty
```

- Pass rule:
  - `gpus.csv` has 1 row (R1) or 8 rows (R2) reading `NVIDIA H200`, compute_cap `9.0`, memory ≥ 143000 MiB;
  - `mirage.txt` is exactly `mirage OK`;
  - `dirty.txt` has 0 lines;
  - `flashinfer.mla` and `sm90 device` are `OK` in the preflight. On R2, `checkpoint` is also `OK`.
- Abort rule: any other GPU or compute capability; `mirage.txt` not `mirage OK` after 20 min; a dirty tree. Release
  the node, because without the native core `device=auto` falls back to the fake runtime and nothing measured is MPK.
- Proof: `cat $OUT/gpus.csv $OUT/mirage.txt; wc -l < $OUT/dirty.txt`.

## B — smoke on ONE H200, 4-layer synthetic checkpoint, 8 tokens (cap 2 min GPU, R1)

Purpose: prove that the wiring compiles and launches on SM90 before anyone downloads 510.29 GB. The weights are
synthetic, so the ids prove launch and determinism, not quality.

```bash
$PY -m superinfer.mpk.builders.weights --synthetic $OUT/syn --layers 4 --experts 8 --seed 0     # ≈ 2 s, 4 MB on disk
CUDA_VISIBLE_DEVICES=0 SUPERINFER_MPK_RUNTIME=mirage timeout 2m $PY -m superinfer.server --engine mpk --model $OUT/syn \
  --max-model-len 512 --port 30001 --log-format json > $OUT/smoke-server.log 2>&1 &
timeout 100 sh -c 'until curl -sf --noproxy "*" localhost:30001/health; do sleep 2; done'
for i in 1 2; do curl -s --noproxy '*' localhost:30001/generate -H 'Content-Type: application/json' \
  -d '{"input_ids":[0,100,200,300],"sampling":{"max_new_tokens":8,"temperature":0}}' > $OUT/smoke-$i.json; done
pkill -f 'superinfer.server --engine mpk'
$PY -c "import json,sys; a,b=(json.load(open(f'$OUT/smoke-{i}.json'))['output_ids'] for i in (1,2)); print('SMOKE', 'PASS' if len(a)==8 and a==b else 'FAIL', a)"
grep -c '"event":"mpk_step"' $OUT/smoke-server.log; grep '"mpk_runtime_bound"' $OUT/smoke-server.log
```

- Pass rule (all must hold):
  - `/health` 200 within 100 s;
  - `mpk_runtime_bound` reads `"runtime":"mirage"`, `"plan_ops":85`, with no `null` kernel;
  - both requests return 8 `output_ids` and the two lists are identical;
  - `mpk_step` count ≥ 16 (8 per request), every `latency_us` > 0, `peak_hbm_bytes` ≤ 119.85e9;
  - the line `SMOKE PASS`.
- Abort rule:
  - any line `superinfer: MPK V4.1: ...` (a refusal);
  - `"runtime":"fake"` anywhere, meaning a silent fallback;
  - a `Traceback` or `CUDA error` in `smoke-server.log`;
  - no `/health` in 100 s;
  - fewer than 8 ids, or the two lists differing.
  
  Release the node. Do not start R2.
- Proof: `SMOKE PASS [<8 ids>]` plus the `mpk_runtime_bound` line.

## C — only if B passed: download, then MPK on 8 cards (R2)

```bash
df -B1 --output=avail $(dirname $M) | tail -1          # must be ≥ 561e9 (510.29 GB + 10%)
hf download deepseek-ai/DeepSeek-V4.1-Flash --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir $M   # mirror first: docs/checkpoint-v41.md
$PY -c "from superinfer.mpk.builders.weights import open_checkpoint as o; i=o('$M'); print(len(i.shards), i.total_bytes)"   # expect: 48 510286023000
bash scripts/node-preflight.sh $M                      # A's pass rule, 8 rows
```

- Download pass rule: `48 510286023000` exactly, and the `config.json` sha256 matches `8be45ce0…` (docs/mpk-v41-run.md §2).
- Download abort rule: any other shard count or byte total, or less than 561e9 bytes of free disk.
- Load step (cap 3 min preflight + 7 min to `/health` on 8 cards = 80 GPU-min). Command: step `mpk` of
  `bash scripts/run-v41-mpk.sh $M` (docs/mpk-v41-run.md §3).
  - Pass rule: `/health` 200 within 420 s; `mpk_weights_loaded` reports `shards` 48 and `bytes_read`
    510286023000; `memory.used` ≤ 119.85 GB on every card; the 32-token `/generate` returns 32 ids;
    `scripts/blackbox.py` gives `14 passed, 0 failed`.
  - Abort rule: a `superinfer: MPK V4.1:` refusal line, `CUDA out of memory`, no `/health` in 420 s, or fewer
    than 32 ids. Stop. D does not run.
- Proof: `grep mpk_weights_loaded lab/runs/mpk-*/server.log; tail -1 lab/runs/mpk-*/blackbox.txt`.
- Token check (cap 2 min, 16 GPU-min): the 32-token request above plus blackbox. Its pass and abort rules are the last
  two items of the load step.

## D — bench and comparison (cap 12 min, 96 GPU-min; then offline)

```bash
bash scripts/run-v41-mpk.sh $M        # the lab S3 load on both rows; the deepinfer row runs first on the same node
lab/compare.py --rows deepinfer,mpk,ref lab/runs/deepinfer-<tag> lab/runs/mpk-<tag> pending | tee $OUT/verdict.txt
```

- Load: batch 1, input 2048, output 256, greedy, 1 warmup + 5 measured, `lab/configs/s3_mpk.yaml`.
- Pass rule:
  - `lab.txt` ends `COMPLETE` with 5 runs of 256 tokens each;
  - `run.jsonl` holds 1 `run`, ≥ 1280 `step` records, ≥ 1 `kernel` record per plan op, and 1 `summary`;
  - `verdict.txt` prints 5 numbers per row (ttft_ms, itl_p50_ms, itl_p95_ms, tok_s, peak_hbm_bytes), the
    first-32-token diff, and `KEEP` or `STOP`.
- Abort rule: `lab/run.py` exit 2 (fewer than 256 tokens, NaN, or peak HBM > 119.8 GB); compare exit 3 (`REFUSED: <field>`).
- Proof: `tail -3 $OUT/verdict.txt`.
- First-token floor, arithmetic only: 6.5 ms per BF16 decode step. That is ≥ 13.3 s TTFT for a 2048-token prompt if
  prefill runs token by token (docs/mpk-v41-run.md §3). Record the measured value and its ratio to this floor.

## Cost

| Item | Amount | Notes |
|---|---|---|
| R1 smoke (B) | ≈ 2 GPU-min | compile + 2 × 8 tokens on 1 card |
| R1 setup (A) | ≈ 15–20 min of 1-card node time | Mirage native build. The GPU is idle but billed |
| R2 preflight | 3 min × 8 = 24 GPU-min | |
| R2 load to `/health` | 7 min × 8 = 56 GPU-min | |
| R2 token check | 2 min × 8 = 16 GPU-min | |
| R2 serving measurement (D) | 12 min × 8 = 96 GPU-min | the number the rental is for |
| R2 total by caps | 192 GPU-min | the owner's figure is 195. The 3 GPU-min difference is the compare and the log copy (≈ 22 s on 8 cards) |
| R2 download | 510.29 GB of disk, ≥ 561e9 bytes free | At 1 GB/s that is 8.5 min, or 68 GPU-min of an idle 8-card node. At 200 MB/s it is 42.5 min, or 340 GPU-min. B exists to protect this cost |

## Verdict

- R1 cannot prove the wiring today: B would print the refusal at `bind.py:166-171` (24 of 85 ops without an SM90
  task), and the wiring at `bind.py:174` does not exist yet.
- R2 has three more blockers that wiring does not touch: `weights.py:269`, `launch.py:161` and `bind.py:162-165`.
- Neither rental is approved.

RENTAL: NO-GO — superinfer/mpk/builders/bind.py:174 has no PersistentKernel wiring, and bind.py:166-171 refuses 24 of 85 smoke-plan ops (276 of 841 full) that have no SM90 task
