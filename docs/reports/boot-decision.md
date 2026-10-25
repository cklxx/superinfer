# Boot decision, second run — DeepSeek-V4.1-Flash on 8×H200

Run 2026-10-25 on branch `lead3` at `083f315`, on a machine with no GPU and no flashinfer (torch `2.14.1+cpu`, Triton
importable). `.venv` is a link to the main checkout's venv. Every number below comes from a command run in this
worktree.

## 1. `bash scripts/boot-check.sh`

```
LOCAL-CHECK: PASS — 7/7 checks passed
```

## 2. `bash scripts/node-preflight.sh tests/server/models/checkpoints/deepseek_v4_1` (exit 1)

```
flashinfer.mla         FAIL — pip install flashinfer-python, then re-run; attention stays torch without it
sm90 device            FAIL — the sheet is written for H200 (SM90) only
checkpoint             FAIL (shards=0 tokenizer=no config=yes) — S3 needs all three
NODE-PREFLIGHT: FAIL
```

All three failures come from this machine, not the code. It has no flashinfer and no CUDA device. The fixture
directory holds only `config.json` and no weights. The script also prints a fifth line, `devices=0 cc=None`, from the
python heredoc of check 2, because that heredoc's stdout is not redirected.

## 3. `bash scripts/boot-rehearse.sh` (exit 0)

```
STEP s0-check     exit=0    25s PASS
STEP s0-probe     exit=0     1s PASS
STEP m1           exit=0    27s PASS
STEP m2           exit=0     2s PASS
STEP m3           exit=0     2s PASS
STEP m7           exit=0    10s PASS
STEP s3-routes    exit=0     1s PASS
STEP s3-bench     exit=0     0s PASS
TOTAL 69s
REHEARSAL: PASS
```

## 4. Tests

- `.venv/bin/python -m pytest -q tests`: `66 passed, 21 skipped, 1 warning in 27.87s`, exit 0.
- `bash scripts/gate.sh`: exit 0. Black-box pytest `66 passed, 21 skipped`. Synthetic smokes: serve 1/1 PASS,
  short 1/1 PASS, speculation 4/4 PASS (draft_tokens 0/1/3/5).

## 5. `docs/boot-execution.md` against the tree

| # | where | the sheet says | the tree today |
|---|---|---|---|
| 1 | `docs/boot-execution.md:14` | the flashinfer gate is at `deepinfer/platform.py:228` | `:228` is `platform_facts`. The gate (`_BUILD_CAPABILITIES["flashinfer_mla_sparse"]`) is at `deepinfer/platform.py:239`. |
| 2 | `docs/boot-execution.md:15`, `:18` | the preflight checks three things that decide the run | The engine's `index_topk` path (`deepinfer/model_executor/models/v4_modules/index_attn.py:631` → `superinfer/kernels/fused/topk.py:265`, default `sglang_v2`) now JIT-builds with nvcc and tvm-ffi on first use (`superinfer/kernels/upstream/sglang_dsv4_topk/__init__.py:52`). `scripts/node-preflight.sh` checks neither, and the sheet does not mention them. |
| 3 | `docs/boot-execution.md:30` | `pytest -q tests/server/kernels -m "not device"` | No `device` marker exists; `pyproject.toml:35-42` registers `gpu`. The filter deselects 0 of 32 tests (here: 11 passed, 21 skipped). On the node the 21 GPU tests run, including JIT builds, inside S0's 3-min cap. |
| 4 | `docs/boot-execution.md:36` | `grep -c '"role"' $OUT/probe.json`, 83 role rows expected | The probe writes 49 role rows: 107 JSON rows (58 kernel + 49 role) plus 1 summary line (`roles: 47 resolved, 2 torch fallbacks: deepseek_v4_1/attention[] deepseek_v4_1/candidate_index[]`). Here `--require-role-table` exits 1. |
| 5 | `docs/boot-execution.md:36` | `tail -1 $OUT/probe.txt` | No command writes `probe.txt`. The summary line is the last line of `probe.json`. |
| 6 | `docs/boot-execution.md:49-57` | M2 measures the "attention chain" | The harness pins the SM90 profile without build capabilities and refuses anything but `torch_sparse_attention` (`superinfer/bench/kernels.py:244-259`; its docstring at `:8` calls it the "sparse attention fallback"). M2 never runs `flashinfer_mla_sparse_sm90` or the copied ports in `superinfer/kernels/upstream/{flashinfer,flashmla}`. So on H200, M2 measures the fallback that `:20-21` calls "not the design". |
| 7 | `docs/boot-execution.md:59-77` | M1–M7 are the kernel acceptance | None of the five upgraded roles has an M step. M3 calls `deep_gemm.fp8_fp4_mqa_logits` (the `index` role). `candidate_index`, `decode_index`, `index_topk` and `rope_cast` run only inside S3. The copied attention ports run nowhere in the sheet, because the engine calls the wheel (`attention_backend.py:286`). |
| 8 | `docs/boot-execution.md:86` | `kill $(cat $OUT/server.pid)` | `:82` never writes `server.pid`; only the `pkill` fallback kills the server. |
| 9 | `docs/boot-execution.md:3`, `:6-7` | "six steps", "wall clock ≈ 38 minutes" | The sheet has 7 sections (S0.0, S0, M1, M2, M3, M7, S3) and the rehearsal prints 8 STEP lines. The caps add up to 3 + 20 + 12 = 35 min, or 55 min with S0.0. |
| 10 | `docs/boot-execution.md:3`, `:9` | "every command below ran here"; S0.0 has "no GPU-minute charge" | The rehearsal's s0-probe (`scripts/boot-rehearse.sh:34`) runs without `--require-role-table`, and S0's pytest is not rehearsed. S0.0's 20-min cap on a rented 8-GPU node bills up to 160 GPU-min. 175 is occupied GPU-min; worst-case node time is 55 min × 8 = 440 GPU-min. |
| 11 | `docs/boot-execution.md:107-119` | rehearsal TOTAL 54s, "reproduces this in 54 seconds" | Today it takes 69s: s0-check 25 vs 20, m1 27 vs 20, m2 2 vs 1, m7 10 vs 8, s3-routes 1 vs 0, s3-bench 0 vs 1. |

The 175-GPU-min sum (24 + 15 + 20 + 10 + 10 + 96) and the thresholds still match `superinfer/bench/kernels.py:62-66`:
M1 ≤ 1e-2, M2 ≤ 1e-2, M3 ≥ 0.95, M7 ≤ 2e-2. `bash scripts/boot-check.sh` still prints 7/7. I did not edit the sheet.

## 6. `docs/kernel-matrix-v41.md`

The file is four merged branch sections, with three `#` titles at `:1`, `:35` and `:138`. 14 table rows carry
`pending device`: `:15`, `:19`, `:20`, `:21`, `:24` in the main matrix; `:41`, `:70`, `:95`, `:122` in the
appended role tables; `:143-147` for the candidate_index implementations. They cover 6 roles: attention, index,
candidate_index, decode_index, index_topk and rope_cast. 5 rows are `pending adapter`/`pending shapes` (`:16`, `:17`,
`:18`, `:22`, `:23`), and no device run fills them: moe, gate, mhc, absorb_einsum, plus rope_cast in the microbench.
Two rows disagree with each other. Attention appears twice (`:15`, `:95`). For rope_cast, `:23` says "pending shapes"
while `:122` says "pending device" with a `bench/small` command.

What one H200 running `bash scripts/bench-kernels.sh` fills: 5 rows, with outer caps of 25 + 15 + 20 + 20 + 15 = 95
min, plus 5 × 2 min of non-gating rows, so at most 105 min on one GPU. `--dry-run` case counts:

| role | microbench cases | implementations the microbench compares | not compared there |
|---|--:|---|---|
| attention | 12 (4 shapes × 3) | torch, flashinfer (wheel), flashmla (`vendor/FlashMLA @ 2e5429f`, expected error row) | copied FlashInfer/FlashMLA ports: `si_*` rows not added (`:114-117`) |
| index | 2 | deep_gemm (baseline only) | — |
| candidate_index | 4 | triton (vLLM port), torch | triton-fp8mma, dense_gather, handwritten → `bench/indexer_idxc.py` |
| decode_index | 6 | deep_gemm, triton (`VARIANT="vllm"`), torch | sglang → `bench/indexer_paged_decode.py` |
| index_topk | 4 | triton (`sglang_v2`), chain | sglang_v1 → `bench/small/fused_topk_remap.py` |

rope_cast is filled only by `bench/small/rope_cast.py`. With the four per-role scripts and the device pytests, all 6
`pending device` roles get an H200 number. The bench run is not part of the 175 GPU-min.

## 7. Claims only a device can settle

1. On H200 with `flashinfer-python==0.7.2.post1` and Triton, `probe --require-role-table` exits 0. Here it exits 1
   with 2 torch fallbacks (attention, candidate_index). Settled by S0.
2. The JIT builds succeed on the node image: `sglang_v2` top-k (nvcc + tvm-ffi) and FlashInfer FA3 MLA. Their
   first-use compile time has to fit S0's 3-min pytest and S3's 7-min `/health` window. Settled by S0 and S3.
3. `deep_gemm.fp8_gemm_nt` accepts FP32 128×128 scales (`superinfer/bench/kernels.py:223`, TODO(h200)) with
   `kernel_rms_rel_err ≤ 1e-2`. Settled by M1.
4. M2 `max_abs_err ≤ 1e-2` with no OOM at context 131072, and M3 `topk_overlap ≥ 0.95` at 8192. Settled by M2 and M3.
5. The engine loads the checkpoint and gives `/health` 200 in ≤ 7 min. Its four serving numbers (TTFT, p50/p95 ITL,
   tok/s, peak HBM) and 32 token ids match `examples/offline_inference.py`. Settled by S3.
6. The SM89 orderings hold on SM90, including the `sglang_v2` 8-CTA cluster paths that do not exist on SM89. On SM89:
   `sglang_v2` won 27/27 top-k shapes, `vllm` decode_index was 18.0% lower, and `vllm` rope_cast was 37.25 vs 43.22 µs
   at 512 tokens. Settled by `bench-kernels.sh` and the per-role benches.

Mismatches 2–5 need fixing in the sheet and the preflight before the node starts. None of the fixes needs a GPU.

RENTAL: GO — 8xH200, 175 GPU-min, first abort at S0
