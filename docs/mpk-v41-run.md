# V4.1 on MPK — operator sheet

This sheet is for whoever runs the rented 8×H200 session. It assumes no other reading. One command produces
everything needed to keep optimising offline: the DeepInfer row, the MPK row and the comparison, all as files
under `lab/runs/`. §10 is the lead's interface contract. It is the authority behind the steps, and nobody needs
to read it to run them. The DeepInfer node steps that stand alone (S0, S3) are in `docs/boot-plan.md`.

## 0. What a session settles today

Engram is refused during `preflight`, before checkpoint loading or device checks: the default full run exits 3
and records `REFUSED`, with zero GPU-minutes. The one-line report names layers 1,14 and the bundled release's
capacity facts: tables 366.22 GiB, 45.78 GiB per rank over 8, 82.10 GiB of the 111.62 GiB budget, and 29.52 GiB
headroom per rank. Totals use the operator sheet's rounded components (36.32 + 45.78 = 82.10 GiB).

`--drop-engram-layers 1,14` explicitly selects the incomplete decoder (the bare flag still selects all configured
Engram layers). Its `plan.json` keeps layers 1,14 in `unmodeled`
and `dropped_engram_layers`; the rank plans request no gathers for them. The session log, MPK run record,
collected `summary.json` and `comparison.txt` each name `ENGRAM-FREE SUBSET: layers 1,14 lookups not run`.
Other plan gaps and device checks still apply. The CPU `--dry-run` audits and prints the default device refusal,
then continues its four-layer synthetic rehearsal. The synthetic config retains the release's Engram IDs `[1,14]`;
with the subset flag, both omissions remain named in the rehearsal's plan and run record.
CPU rehearsals copy each lab config into the session and set its wall-clock cap to `LAB_TIMEOUT_S` (720 seconds
by default). The copied config records that cap and preserves the five-request load; production configs keep
their original caps.

The subset preflight prints one `DROP Engram` line per layer with its BF16 table bytes and each owning rank's
row range and bytes, then two exact eight-rank tables, `wired` and `subset`. The wired capacity baseline is the
header-derived device weights of wired tasks plus the configured BF16 Engram row tables; it does not authorize
SM90 Engram execution. KV, activations and runtime workspace are excluded from this weight capacity audit.
The budget is 119,850,000,000 bytes per rank (0.85 × 141,000,000,000). Every row prints component bytes, total
bytes and remaining budget. `plan.json` saves the same audit under `engram_budget`.

Run the audit alone, without loading weights or checking a device:

```sh
$PY -m superinfer.mpk.adapters.mirage.run_preflight --drop-engram-layers 1,14 --ranks 8 --record /tmp/mpk-plan.json
```

For the bundled release, layer 1 removes 196,611,158,016 bytes and layer 14 removes 196,616,541,184 bytes.
All eight ranks own a row block of each table. Ranks 3 and 7 each own one extra 512-byte row of layer 14.
The wired capacity sums to 705,183,386,624 bytes, and the subset sums to 311,955,687,424 bytes. These exact
figures replace rounded-component arithmetic for the subset comparison. Planning fails if a dropped layer
retains a wired consumer or if `subset_bytes + dropped_bytes != wired_bytes` on any rank; both printed totals
must also equal the sum of their rows.

## 1. Before renting (any machine, no GPU, ≈ 1 min)

```sh
git status --porcelain                  # must print nothing: the command refuses a dirty tree
bash scripts/run-v41-mpk.sh --dry-run   # must end with STEP compare ... PASS, exit 0
```

The dry run starts the real MPK server on the CPU adapter (`SUPERINFER_MPK_RUNTIME=cpu`: the plan executed with real
torch maths) against a tiny 4-layer synthetic checkpoint (`weights --synthetic --layers 4 --tiny`) it generates under
`lab/runs/mpk-*/checkpoint`. It then gets real tokens through
`/generate`, runs `scripts/blackbox.py` and the S3 load, and writes `run.jsonl`. The DeepInfer row is printed
as commands and not run. The ref row is pending, or, with `--ref-url`, measured against that URL: any
OpenAI-compatible server works as a CPU stand-in, e.g. `$PY -m superinfer.server --engine stub --port 30100 &`
then `--ref-url http://127.0.0.1:30100`. The stand-in has no checkpoint, so its row borrows the mpk row's
synthetic model facts and records `device: cpu`. Every number in the table reads `pending device`, because CPU-adapter timings
are CPU wall time. The last line is `VERDICT: pending device`.

On a branch without MPKWEIGHT (`superinfer/mpk/builders/weights.py`) or MPKBIND (`superinfer/mpk/builders/bind.py`),
the `mpk` step prints `FAIL (dependency absent: <module>)`, records a pending run and continues. The dry run then
still exits 0. **Do not rent on such a branch**: on the node, the same step would fail for real.

## 2. Node setup (once per node, ≈ 15 min)

The setup through the five bootstrap preflight rows is one command on the CUDA 12.4 image:

```bash
export TMPDIR=/data/tmp
bash scripts/node-bootstrap.sh
```

It uses the repo venv throughout the node flow and supplies the CUDA, Mirage source and shared-library defaults.
For the CPU rehearsal, set `CUDA_HOME` to a local CUDA 12.x toolkit and add `--cpu`; the native import and packed
codegen checks still run, and the device check prints its skip reason. See `docs/boot-execution.md` S0.0 for
overrides and the optional full model preflight. Source `scripts/node-env.sh` to reuse these exports in the shell
for the subsequent commands below.

From the repo root of a clean checkout of the branch the lead names:

```sh
export W=$PWD M=/data/models/DeepSeek-V4.1-Flash-1017 PY=$PWD/.venv/bin/python   # CUDA torch in this venv
export OUT=/data/boot/v41-mpk-$(date -u +%Y%m%dT%H%MZ); mkdir -p $OUT              # for §7 and §8 only
sha256sum $M/config.json     # must equal 8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
$PY -c "import superinfer.mpk.builders.bind, superinfer.mpk.builders.weights, superinfer.logs.run_log"   # no error
```

The weights download is `docs/boot-plan.md` P3. Next, the native Mirage core: without it `device=auto` on a CUDA
node refuses to bind (it never falls back to the CPU adapter), and the MPK row fails.

```sh
uv pip install --python $PY z3-solver==4.16.0.0 "cuda-python<13" graphviz safetensors   # the venv has no pip module
git clone -b mpk https://github.com/mirage-project/mirage ~/projects/mirage-mpk 2>/dev/null || true   # must contain 63af900
nvcc --version | tail -1                      # 12.x: use it. 13.x fails on dim3. Otherwise fetch 12.8 without root:
bash scripts/build-mirage-native.sh --fetch-cuda12 ~/.cache/superinfer/cuda-12.8      # 58 s, 3.1 GB, sha256-checked
[ "$(g++ -dumpversion | cut -d. -f1)" -gt 14 ] && export NVCC_CCBIN=g++-14         # nvcc 12.8 rejects gcc > 14
CUDA_HOME=<cuda 12.x root> bash scripts/build-mirage-native.sh   # 4 artefacts, sizes printed; a second run says unchanged
$PY -c "from pathlib import Path; from superinfer.mpk.adapters.mirage.bind import _mirage_unavailable as u; from superinfer.mpk.adapters.mirage.runtime import RUNTIME_ROOT as r; print(u(Path(r)))"   # must print None
git status --porcelain    # must still print nothing (the artefacts are gitignored); else stop
```

The expected artefact sizes, measured on 2026-10-26 with CUDA 12.8:

| artefact | bytes |
|---|---:|
| `_native/lib/libabstract_subexpr.so` | 3124592 |
| `_native/lib/libformal_verifier.so` | 3394024 |
| `deps/` (2229 headers) | 181439465 |
| `_native/core.cpython-312-x86_64-linux-gnu.so` | 10716512 |

Before renting, prove the smoke kernel compiles: `docs/boot-execution.md` B0, `wire --compile-only`, PASS in 23 s on
a machine with no GPU.

## First smoke (GPU 0, one H200, before the 510 GB download)

The cheapest device test of the wiring. It needs §2's native Mirage core, not the checkpoint. The brief estimates
about two minutes of GPU time. **No device time has been measured.** Offline, codegen plus the nvcc build of the same kernel took 23 s (`wire --compile-only`, docs/boot-execution.md B0).

```sh
$PY -m superinfer.mpk.builders.weights --synthetic $OUT/syn4 --layers 4 --experts 8 --seed 0     # 6.21 GB plan
CUDA_VISIBLE_DEVICES=0 $PY -m superinfer.mpk.adapters.mirage.wire --smoke $OUT/syn4 --tokens 8 2>&1 | tee $OUT/smoke.txt
```

The command does two things, one request each, and prints `SMOKE ...` lines:

1. **The full 4-layer plan (85 ops) is bound and refused.** Read the line `SMOKE full plan refused: Mirage runtime:
   6 plan op kinds have no SM90 task (attend_merge, attend_split, attn_inverse_rope, index_logits, index_topk,
   router_topk)`. That is all this plan can show: 65 of its 85 ops have a registration function and 20 do not
   (`wire.UNWIRED_GLUE`). Wiring cannot get past the refusal until those kinds have SM90 tasks. A run of the
   4-layer plan proves the refusal and the memory check, nothing about the kernels.
2. **The head-only subplan of the same checkpoint is wired, compiled, launched and checked.** `wire.head_only`
   keeps embedding → final_norm → lm_head → argmax_partial → argmax_reduce. These are 5 ops with 4 of the 12
   registration functions. The weights go through the real path: `bind_runtime(device="mirage")`, the
   serving streamer, `fuse_weights`, `wire_plan`, `PersistentKernel.compile`. The synthetic writer stores zeros
   for tensors over 1 MB, so the smoke reseeds `embed.weight`, `head.weight` and `norm.weight` on the device
   (seed 0) before wiring. It then generates 8 tokens from prompt `[0]`. It compares them with an fp32 torch
   reference of the same graph. A second request with prompt `[1]` cannot be served from the first launch, so it
   exercises the re-init and relaunch path.

| Pass | Abort / what it means |
|---|---|
| `SMOKE runtime mirage`, then `SMOKE PASS`: device ids equal the reference ids for both prompts; `SMOKE launches 2`. PASS requires the runtime to be `mirage` | — |
| ids differ only where the printed top-2 margin is below bf16 resolution (≈ 1e-2 of the logit scale) | a bf16 near-tie, not a wiring bug: record it, the wiring is proven |
| ids differ with a large margin | a registrar's grid, partition or weight layout is wrong: keep `smoke.txt` and the generated `test_rank0.cu` under `/tmp/mpk-v41-*` |
| a Python error naming `argmax_partial_sm100` or a task type at compile | the native task_register.cc does not emit that sm100 task in an SM90 build (unverified on this tree) |
| the second prompt hangs or differs while the first passes | `WiredKernel._reinit` (the re-run of compile's `init_func`) is wrong; the first request alone still proves the wiring |

What a pass proves: the table → `PersistentKernel` path. That covers buffer naming, weight upload and fusion, the
offline meta tensors, compile, launch and token readback, for the embedding, rmsnorm_hopper, linear_swapAB_hopper
and argmax registrars. It proves nothing about the other 8 registrars (linear-with-residual, silu, the MoE trio,
moe_mul_sum_add, paged attention, the wv_group split). They run only once the 6 unwired kinds exist.

## 3. The one command (cap ≈ 35 min)

```sh
bash scripts/run-v41-mpk.sh $M [--ref-url http://HOST:PORT]
```

It runs five steps in order and stops at the first failure. Each step prints
`STEP <name> exit=<n> <seconds>s PASS|FAIL`. A failure ends with `FAILED at step <name>` and the log paths.

| Step | What it does | GPUs | Cap |
|---|---|---|---|
| `preflight` | clean tree, venv imports, `$M/config.json`, 8× H200 in `nvidia-smi`, ports 30000/30001 free | — | seconds |
| `deepinfer` | kernel probe, then `superinfer.server --engine deepinfer --ep 8 --max-model-len 4096 --max-num-seqs 4 --draft-tokens 0` on port 30000, `/health`, `lab/run.py lab/configs/s3_serve.yaml`, server stopped, `run.jsonl` collected | 0–7 | 7 min to `/health`, 12 min lab |
| `mpk` | `CUDA_VISIBLE_DEVICES=0 superinfer.server --engine mpk --max-model-len 4096 --mpk-max-batch-size 1` on port 30001, `/health`, one 32-token `/generate`, `scripts/blackbox.py`, `lab/run.py lab/configs/s3_mpk.yaml`, server stopped, `run.jsonl` collected | 0 | 7 min to `/health`, 12 min lab |
| `ref` | without `--ref-url`, pending. With it: `lab/run.py lab/configs/s3_serve.yaml --backend ref --url URL` (the same load through `/v1/completions`, streamed; no `/server_info` needed), `run.jsonl` collected with engine `ref`, runtime `external` and `commit.sha` the server's `/version` (else `unknown`). Start the vLLM/SGLang server yourself on `$M`, after the `mpk` step frees the GPUs | as the server's | 12 min lab |
| `compare` | `lab/compare.py --rows deepinfer,mpk,ref <deepinfer dir> <mpk dir> <ref dir or pending>` | — | seconds |

Both rows send the same load: batch 1, one request at a time, input 2048, output 256, greedy, `ignore_eos`,
prefix reuse off, speculation off, 1 warmup and 5 measured requests. Overrides by environment: `PY`, `RUNS`,
`DEEPINFER_PORT`, `MPK_PORT`, `HEALTH_TIMEOUT_S` (420), `LAB_TIMEOUT_S` (720).

### Expected first-token time

**No measured value exists.** This is a floor from arithmetic, not a measurement. One decode step at batch 1
reads every non-routed weight plus 6 of 384 routed experts per layer. With the plan's BF16 tasks that is
31.43 GB, so at 4.8 TB/s a step takes at least **6.5 ms**. The builder plans decode only, so if prefill runs the
prompt one token per step, first-token time is at least prompt tokens × 6.5 ms. That is **≈ 26 ms** for the
4-token `/generate` check and **≈ 13.3 s** for a 2048-token S3 request, about 15 s per request with 255 decode steps.
On the full checkpoint the server refuses before serving (§0), so none of these are reached. Record any measured
TTFT next to its ratio to the floor.

## 4. Abort conditions

The command aborts on the first five rows by itself. Watch for the other three and stop it with Ctrl-C (the
server is killed on exit).

| Condition | Where it shows | Action |
|---|---|---|
| any preflight check fails | `STEP preflight ... FAIL` and the failing check | fix the node or checkout, rerun the command |
| `/health` not 200 within 7 min, or the server exits | `server exited before /health` or `/health not 200`, then the last 5 server log lines | expected for `mpk` on the full checkpoint (§0). Otherwise read `server.log` |
| a request returns fewer than 256 tokens, or the engine errors | `lab/run.py exit 2` (aborted) | engine failure, not a slow run. Keep the logs |
| non-finite output, or peak HBM > 119.8 GB per GPU | `lab/run.py exit 2` and the abort reason in its output | numerical or memory failure |
| `compare` refuses (exit 3) | `REFUSED: <field> differs` | a setup error: the rows ran on different checkpoints, loads or commits, or on a dirty tree |
| `CUDA out of memory` or `Traceback` in a `server.log` | `tail -f lab/runs/*-<stamp>-*/server.log` | stop the command, go to §8 |
| `memory.used` on any GPU > 0.85 × 141 GB after load | `mem-after-load.csv` in the row directory | stop, go to §8 |
| more than 35 min wall clock | the clock | stop, go to §8 |

## 5. Log locations

Everything stays under `lab/runs/` (gitignored), named with one stamp and the short commit `<stamp>-<sha7>`:

| Path | Content |
|---|---|
| `lab/runs/v41-mpk-<stamp>-<sha7>/session.log` | the full console output, every `STEP` line |
| `lab/runs/v41-mpk-<stamp>-<sha7>/gpus.csv`, `model-config.sha256` | preflight facts |
| `lab/runs/v41-mpk-<stamp>-<sha7>/comparison.txt` | the table, token diffs and `VERDICT` |
| `lab/runs/deepinfer-<stamp>-<sha7>/` | `run.jsonl`, `server.log`, `kernels-probe.jsonl`, `mem-after-load.csv`, `lab/` and `lab.txt` (the lab run and its console), `summary.json`, `records.jsonl`, `config.yaml` |
| `lab/runs/mpk-<stamp>-<sha7>/` | the same, plus `first.json` (the 32-token request) and `blackbox.txt`. The dry run adds `checkpoint/` |

`run.jsonl` is the run log: one record per event (`run`, `step`, `kernel`, `summary`), each with `type` and
`time`. Its schema is `docs/log-schema.md`, checked by `superinfer/logs/run_log.schema.json`. Inspect one with
`$PY -m superinfer.logs.run_log show <row dir>`.

## 6. The comparison

The command prints it as its last step. To rerun it offline, or for the rows a failed session did reach:

```sh
$PY lab/compare.py --rows deepinfer,mpk,ref lab/runs/deepinfer-<stamp>-<sha7> lab/runs/mpk-<stamp>-<sha7> pending
$PY lab/compare.py --rows deepinfer,mpk,ref lab/runs/deepinfer-<stamp>-<sha7> pending pending   # mpk failed
```

`pending` stands for a row without a run. The output shows:
- the facts the rows share, then one table row per engine with the five numbers `ttft_ms`, `itl_p50_ms`,
  `itl_p95_ms`, `tok_s` and `peak_hbm_bytes`;
- the first-32-token diff of every request against deepinfer (`identical` or `first diff at i: a vs b`);
- `VERDICT:`.

A cell reads `pending device` when it was not measured: a null, a cpu row (the CPU adapter), or a missing row.
Any such cell in the deepinfer or mpk row makes the verdict `VERDICT: pending device` (exit 0). Otherwise
`KEEP` (exit 0) requires both: MPK's p95 inter-token latency ≤ 0.80 × DeepInfer's, and the first 32 token ids
identical in every request. Anything else is `STOP` (exit 1). Exit 3 is a refusal: model revision, model config
hash or load differ between two rows, the commit differs between deepinfer and mpk, or either ran on a dirty tree.

### The optimisation loop (one iteration)

```sh
$PY lab/optimise.py top lab/runs/mpk-<tag>          # the 3 roles with the largest total_us, each with its candidate
# change one role to its candidate (one commit), rerun the command, then:
$PY lab/optimise.py judge lab/runs/mpk-<before> lab/runs/mpk-<after>
```

`top` ranks roles by the summed `total_us` of the run's `kernel` records. It names each role's implementations
from the first table of `docs/kernel-matrix-v41.md`, or `no candidate`. A cpu run (the CPU adapter), or any null
`total_us`, prints `pending device` and ranks nothing.

`judge` refuses (exit 3) runs whose model, load or tree differ. It prints the five numbers before and after, then
`JUDGE: KEEP` (exit 0) only if p95 ITL is lower **and** the first 32 token ids are identical in every request.
Otherwise it prints `REVERT` (exit 1): revert the commit. Unmeasured numbers give `pending device` (exit 2).
Every judge appends a row to the ledger.

### Stop rules and the ledger

`lab/runs/ledger.jsonl` gets one row per run of the command (dry, smoke, full) and per `judge`. A row records the
stamp, kind, commit, step reached, failed step and its last line, GPU-minutes charged at the caps (DeepInfer
8 × 19 min, MPK 1 × 19 min, ref 8 × 12 min, smoke 1 × 5 min, dry 0) and the verdict. Before it spends anything,
the command refuses a smoke or full run (exit 3, `REFUSED: stop rule ...`) when:

| Rule | Trigger | What to do |
|---|---|---|
| (a) | the last two smoke runs failed with the same line (timestamps ignored) | report; fix the cause |
| (b) | the last full run failed before `/health` | report; fix the cause |
| (c) | the last two `judge` rows are both REVERT | report instead of spending more; choose a different change |

Each rule lifts with `--after-fix <commit>`. The commit must be HEAD or an ancestor of it, and must not already be
in the history of the run that triggered the rule. Dry runs are never refused. The smoke run (T6) is
`bash scripts/run-v41-mpk.sh --smoke`: 1 GPU, a 4-layer synthetic checkpoint (`--layers 4 --experts 8 --seed 0`),
then `CUDA_VISIBLE_DEVICES=0 timeout 5m $PY -m superinfer.mpk.adapters.mirage.wire --smoke <checkpoint> --tokens 8`, tee'd to
`lab/runs/mpk-<tag>/smoke.txt` (cap 5 min). The full 4-layer plan refuses at bind (unwired op kinds), and the wire
smoke records that refusal. It then launches the head-only subplan on the Mirage runtime against an fp32 reference.
The step passes only with all three lines `SMOKE runtime mirage`, `SMOKE PASS` and `SMOKE launches 2`. When g++ is
newer than 14 and `g++-14` exists, it exports `NVCC_CCBIN=g++-14`, because nvcc 12.8 rejects gcc 15. A failure
books its first real cause (the exception line of a Traceback, a runtime other than mirage, `SMOKE FAIL`, or an error line) in the ledger,
and rule (a) compares that line.

## 7. Device-only checks of the binding (GPU 0, after the command, ≈ 5 min)

These record the MPKBIND refusals the command does not reach. They use §2's environment.

```sh
# G1: auto selection on the device. Expect the memory refusal with both numbers; record the line.
CUDA_VISIBLE_DEVICES=0 $PY -c "import json; from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph as b; \
from superinfer.mpk.builders.bind import bind_runtime as r; p = b(json.load(open('$M/config.json')), seq_len=2048, max_new=256); \
r(p, device='auto', max_batch_size=1, max_model_len=4096)" 2>&1 | tail -n1 | tee $OUT/bind-auto.txt
# G2: the device run of the bind tests.
CUDA_VISIBLE_DEVICES=0 SUPERINFER_RUN_GPU=1 $PY -m pytest -q tests/mpk/test_cpu_runtime.py 2>&1 | tail -n1 | tee $OUT/bind-tests.txt
# G3: a reduced plan passes the memory check. Expect the refusal naming the 4 op kinds without an SM90 task
# (attend_merge, attend_split, attn_inverse_rope, router_topk; layers 2+ add index_logits, index_topk).
$PY -m superinfer.mpk.builders.weights --synthetic $OUT/syn --layers 2 --experts 8 --seed 0
CUDA_VISIBLE_DEVICES=0 SUPERINFER_MPK_RUNTIME=mirage $PY -m superinfer.server --engine mpk --model $OUT/syn \
  --max-model-len 512 --port 30002 2>&1 | tail -n1 | tee $OUT/bind-reduced.txt
# G4: the serving path on the node on the CPU adapter. Must reach /health 200; stop it after.
$PY -m superinfer.mpk.builders.weights --synthetic $OUT/tiny --layers 4 --tiny
SUPERINFER_MPK_RUNTIME=cpu $PY -m superinfer.server --engine mpk --model $OUT/tiny --max-model-len 512 --port 30002 &
```

| Pass | Abort |
|---|---|
| G1 and G3 each print one line naming the refusal and its numbers or op kinds | a Traceback, `CUDA out of memory`, or any weight read before the memory refusal |
| G2 `4 passed` | a skip or failure |
| G4 `/health` 200, and `/generate` returns ids | G3 falls back silently (it must never print `runtime: cpu`) |

## 8. Copy off and roll back (≈ 3 min)

```sh
pkill -f 'superinfer.server|lab/run.py' || true
tar czf /tmp/v41-mpk-results.tgz lab/runs/*-<stamp>-<sha7> $OUT
```

Copy the archive off the node. Then follow `docs/boot-plan.md` Rollback for the checkpoint and the node clean check.

## 9. What a run cannot produce yet

| Gap | Effect | Owner |
|---|---|---|
| the owned SM90 linear and MoE tasks are BF16-only; the checkpoint is FP8/FP4 | `mpk` fails first, at `map_parameters` (§0) | FP8/FP4 SM90 tasks, or a dequantized checkpoint (which then meets the next gap) |
| the BF16 plan (1102.93 GB) does not fit one H200 | behind the dtype gap: the memory refusal of `bind_runtime` (§7 G1) | an EP split or a reduced checkpoint |
| the ref server's token ids | with `return_tokens_as_token_ids` (vLLM) the diff is real; a server that refuses it gives null ids and a `pending device` diff | — |
| 6 op kinds have no SM90 task (236 of 841 ops; `wire.UNWIRED_GLUE` gives each reason) | a reduced plan stops at the second refusal (G3) | kernel work |
| per-kernel device time | `kernel` records carry `launches`/`total_us` only when the runtime measures them, else null. DeepInfer's carry the probe's resolved names with null timings | runtime profiler |

## 10. Interfaces between MPKBIND, MPKWEIGHT and MPKLOGCMP (lead-owned)

Decided by the lead on 2026-10-25. Where a brief disagrees, this section wins. MPKLOGCMP rewrites §0–§9 into the
operator sheet and keeps this section verbatim at the end. A change here goes through the lead, not a worker.

### I-1 Runtime binding (MPKBIND)

```python
# superinfer/mpk/builders/bind.py; torch and every adapter imported inside functions only
bind_runtime(plan: GraphPlan, *, device: int | str = "auto", max_batch_size: int, max_model_len: int,
             runtime_root: Path | None = None, weights: ParameterMap | None = None,
             config: dict | None = None) -> port.Runtime
```

`superinfer.engine._mpk_v41.require_builder` resolves `bind_runtime` from `superinfer.mpk.builders.bind`, not
from `deepseek_v4_1.py`. `BoundRuntime` is the runner protocol already called by `_mpk_v41.V41Backend`, plus two
methods:

| method | contract |
|---|---|
| `load_weight(name, dtype, shape, data: memoryview) -> None` | one copy to the device; a name absent from `weights` raises naming it |
| `prefill(slot, input_ids) -> row[vocab]` | float32 logits (torch) |
| `decode(slots, token_ids, positions) -> rows` | aligned with `slots` |
| `free(slot)`, `close()` | as today |
| `run_decode(token_ids: list[int]) -> list[int]` | greedy argmax of one `decode` over slots `0..n-1`, positions taken from the runtime's own count |
| `metrics() -> dict` | the I-3 fields below, always all keys present |

Selection is `device="auto"` through `superinfer.mpk.port.select`, which scans `superinfer/mpk/adapters/*` for a `BINDER`
(CR-MPKRT-2, amended 2026-10-26) and applies I-8: with `torch.cuda.is_available()` only adapters serving `cuda` are
candidates (the mirage adapter, chosen when `superinfer.mpk.adapters.mirage.runtime` imports its native core), and when
none can start it raises naming every reason; it never falls back to the CPU. Without CUDA the first adapter with no
accelerator that can run wins: `CPURuntime` (`superinfer/mpk/adapters/cpu/`), which needs torch. When nothing can run,
`bind_runtime` raises one line naming why. `SUPERINFER_MPK_RUNTIME=<adapter name>` (cpu, mirage) forces one adapter; a
forced adapter that cannot start raises and never falls back. No adapter name appears outside `adapters/`;
`tests/mpk/test_port.py` enforces that.

`MirageRuntime` refuses before any weight is read when the plan's parameter bytes exceed 0.85 × the device's
`total_memory`. The refusal is one line naming both numbers. The full V4.1 BF16 plan is 1102.93 GB against
141 GB, so this refusal is the expected single-device outcome until an EP split exists.

`CPURuntime` executes the same plan op by op with torch: BF16 weights fused by `builders/weights.fuse_weights`,
paged KV per slot, split-KV attention with an LSE merge, the config's router scoring. Its module docstring lists the
maths per op. An op it has no maths for, or an input no plan op produces (the compressed layers' indexer today), is
refused at bind time naming the op. The tiny synthetic checkpoint (`--tiny`: small widths, every weight seeded
random, dense layers) gives prompt-dependent, repeatable ids. Its timings are wall clock of CPU arithmetic. Every
consumer prints them as `pending device`.

### I-2 Checkpoint (MPKWEIGHT → MPKBIND)

```python
# superinfer/mpk/builders/weights.py
open_checkpoint(path) -> CheckpointIndex        # .shards: list[str], .dtype, .total_bytes, .tensor_names(prefix)
map_parameters(index, plan) -> ParameterMap     # .entries: {tensor_name: (op_index, weight_key)},
                                                # .unmapped_ops: list[str], .unused_tensors: list[str]
load_shard(index, shard, device="cpu") -> dict  # inspection and tests; not the serving path
```

Engine order, in `V41Backend.start`:
1. `shard_paths`
2. build the plan
3. `open_checkpoint`
4. `map_parameters`
5. a non-empty `unmapped_ops` raises `_MPKUnavailable` in one line: `MPK V4.1: <n> plan ops have no checkpoint
   tensor (first: <a>, <b>, <c>)`
6. `bind_runtime(..., weights=pmap)`
7. stream with the existing `superinfer.engine._safetensors.load_checkpoint(root, runner.load_weight)`

That streamer stays the only serving loader. It reads each shard once, with one copy.

Synthetic checkpoint for the no-GPU path:

```
python -m superinfer.mpk.builders.weights --synthetic DIR [--layers 2 --experts 8 --seed 0]
```

It writes `config.json` (the V4.1 fixture config with layers and experts reduced, every other field unchanged),
at least 2 `*.safetensors` shards plus `model.safetensors.index.json` using the real V4.1 tensor names, and a
`tokenizer.json` that `superinfer.engine.deepinfer_adapter.load_tokenizer` loads (V4.1 under `--engine mpk` takes its tokenizer
there, `superinfer/server/launch.py:190`, with the release fixups of `deepinfer/hugging_face/tokenizer.py`;
corrected 2026-10-26, the first text named `load_hf_tokenizer`). It is generated at run time under the run directory and never
committed. `build_v41_graph` must accept it.

### I-3 Server events (MPKBIND emits, MPKLOGCMP consumes)

The events go through `superinfer.observability.emit`, and the server runs with `--log-format json`. One JSON
object per line in the server log carries these fields, each record with its `time`:

| event | fields |
|---|---|
| `mpk_runtime_bound` | `runtime` (`mirage`/`cpu`), `device`, `plan_ops`, `plan_param_bytes`, `kernels` {op name: kernel name} |
| `mpk_weights_loaded` | `shards`, `tensors`, `bytes_read`, `seconds` (exists today) |
| `mpk_step` | `step`, `request_ids`, `token_ids`, `positions`, `latency_us`, `peak_hbm_bytes` (null on cpu) |
| `mpk_kernels` | `kernels`: list of {`op`, `role`, `kernel`, `launches`, `total_us` (null when not measured)}; every 64 steps and at shutdown |

`metrics()` returns `runtime`, `device`, `plan_ops`, `steps`, `peak_hbm_bytes` and `kernels` with the same
meaning. `mpk_step` is emitted after greedy sampling in `MPKEngine`. Nothing else about `step()` or
`execute_step()` changes.

### I-4 Run log (MPKLOGCMP)

`superinfer/logs/run_log.py` writes `run.jsonl` into the run directory `lab/runs/<engine>-<UTC stamp>-<sha7>/`,
next to `lab/run.py`'s `records.jsonl` and `summary.json`. `docs/log-schema.md` is the prose.
`superinfer/logs/run_log.schema.json` is the machine-checked schema. Every record has `type` and `time`
(ISO-8601 UTC).

| type | fields |
|---|---|
| `run` | `model` {path, revision, config_sha256}, `commit` {sha, dirty}, `engine` (`deepinfer`/`mpk`/`ref`), `runtime` (`deepinfer`/`mirage`/`cpu`/`external`), `load` {config_sha256, batch, input_len, output_len, repetitions, seed}, `device` {name, cc, count} or `cpu`, `start` |
| `step` | `request_id`, `step`, `token_id`, `latency_us`, `hbm_bytes` (null when unknown) |
| `kernel` | `role`, `op`, `kernel`, `launches`, `total_us` (null when unknown) |
| `summary` | `ttft_ms`, `itl_p50_ms`, `itl_p95_ms`, `tok_s`, `peak_hbm_bytes` |

`step` records come from the client's stream for all three engines, so the rows are measured the same way. The MPK
row adds the server-side `mpk_step` and `mpk_kernels` events. The DeepInfer row's resolved kernel names come from
`python -m superinfer.kernels.probe --platform sm90 --json`, with `total_us` null. The `ref` row has
`step`/`summary` only, and its `commit.sha` is the external server's version string.

### I-5 Comparison (MPKLOGCMP)

```
lab/compare.py --rows deepinfer,mpk,ref <dir> <dir> [<dir>]
```

`serve` stays an alias of `deepinfer`, because existing tests use it.
- **Numbers:** the five numbers are `ttft_ms`, `itl_p50_ms`, `itl_p95_ms`, `tok_s` and `peak_hbm_bytes`, plus the
  first-32-token diff per paired request (`identical`, or `first diff at i: <a> vs <b>`).
- **Refusals:** exit 3, naming the field, when `model.revision`, `model.config_sha256` or `load.*` differ between
  any two rows, when `commit.sha` differs between `deepinfer` and `mpk`, or when either of those two is dirty.
- **`pending device`:** a cell reads `pending device` when its run has `device: cpu` (the CPU adapter) or a null
  value. With any pending cell the verdict line reads `VERDICT: pending device` and the exit is 0. Otherwise the
  verdict is `KEEP`/`STOP` from `lab.rules._mpk_verdict`.

### I-6 The one command (MPKLOGCMP)

```
scripts/run-v41-mpk.sh <model-dir> [--ref-url URL] [--dry-run]
```

On the node, in this order, stopping at the first failing step:
1. preflight
2. DeepInfer server `--ep 8` plus `lab/run.py lab/configs/s3_serve.yaml`, then stop it
3. MPK server on GPU 0 plus `lab/run.py lab/configs/s3_mpk.yaml`, then stop it
4. `ref` with the same load against `--ref-url`, if given
5. `lab/compare.py --rows`

The script prints `STEP <name> exit=<n> <s>s PASS|FAIL`, keeps every log, and on failure names the step.

`--dry-run` needs no GPU. It generates the tiny I-2 synthetic checkpoint into the run directory and runs step 3 for
real on the CPU adapter: the server starts, tokens come out through `/generate`, and `run.jsonl` appears. Steps 2
and 4 are recorded as `pending device`, and the comparison prints its table with `pending device` cells. Exit 0.

### Merge order and test rule

Merge order is MPKWEIGHT, then MPKBIND, then MPKLOGCMP. A merge must not lower the passing count of
`.venv/bin/python -m pytest -q tests`, delete an assertion without a replacement that checks the new contract,
or add a skip. The `unbound GraphPlan` case in `tests/mpk/test_missing_checkpoint.py` may go only together with
the MPKBIND test that the engine starts on a bound runtime (`tests/mpk/test_cpu_runtime.py` today).

### I-7 Kernel-record role names (lead decision, 2026-10-26)

`kernel` records keep `role` = the plan stage (`attn`/`embed`/`head`/`moe`), as emitted today. `lab/optimise.py` maps
the record's `op` (not its `role`) to a `docs/kernel-matrix-v41.md` role through one explicit table:

| plan op | matrix role |
|---|---|
| `attend_split`, `attend_merge` | `attention` |
| `index_logits` | `decode_index` (the MPK plan is decode-only) |
| `index_topk` | `index_topk` |
| `attn_inverse_rope` | `rope_cast` |
| `router_gate`, `router_topk` | `gate` |
| `experts_w13`, `experts_act`, `experts_w2`, `moe_combine`, `shared_w13`, `shared_act`, `shared_w2` | `moe` |
| `wv_group` | `absorb_einsum` |
| `q_a_kv_proj`, `q_b_proj`, `o_proj`, `lm_head`, `attn_norm`, `q_a_norm`, `ffn_norm`, `final_norm`, `embedding`, `argmax_partial`, `argmax_reduce` | none: `top` prints `no matrix role` |

A plan op missing from the table is an error naming it, not a silent `no candidate`.

### I-8 Automatic adapter selection (lead decision, 2026-10-26, from NOFAKE's report)

`port.select()` with no name and no accelerator must not fall back across device kinds:
- **A CUDA device is visible** (`torch.cuda.is_available()`): selection is `select(accelerator="cuda")`. The first
  adapter whose `accelerators` contains `"cuda"` and that can run wins. If none can run, it raises
  `RuntimeError` naming every adapter's reason. An adapter with `accelerators == ()` (the CPU one) is never chosen on a
  CUDA node unless it is forced by name.
- **No CUDA device:** the first adapter with `accelerators == ()` that can run wins, else `RuntimeError` with the
  reasons.
- **`SUPERINFER_MPK_RUNTIME=<name>`** still forces one adapter, with no fallback.
- `port.py` reads device kinds generically and still names no adapter.

A test covers both cases: on a CUDA node, a stubbed CUDA adapter that is unavailable raises, and the result is never
the cpu adapter; on a CPU-only node, the cpu adapter is chosen.
