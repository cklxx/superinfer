# V4.1 on MPK — node run sheet

This file holds every node step for DeepSeek-V4.1-Flash on the MPK engine. It is the only place they live.
Other files point here. The DeepInfer baseline steps (S0, S3) stay in `docs/boot-plan.md`; this sheet calls them
by name. Branch: `v41-mpk`. The evidence behind each claim is in `docs/reports/v41-mpk.md`.

## 0. What a node run can settle today

Read this first. On branch `v41-mpk` the MPK server **cannot emit a V4.1 token**. The steps below still run,
and each has a known expected outcome. Recording that outcome is the point of the session.

| Step | Expected today | Why |
|---|---|---|
| N1 environment | passes | checks only |
| N2 device tests `-m gpu tests/mpk` | 1 failed (kernel names), 1 xfailed (sparse attention) | 7 op kinds in the V4.1 plan have no SM90 task (§5) |
| N3 DeepInfer S3 baseline | the boot-plan S3 numbers | DeepInfer is independent of MPK |
| N4 MPK server | exit 1, one line: `... V41BUILD builder has no bind_runtime() ...` | nothing executes a `GraphPlan` (CR-V41SERVE-1) |
| N5 MPK S3 + verdict | not reached | needs N4 to serve |

Even after `bind_runtime` exists, one H200 cannot hold the plan. Its BF16 weights are **1102.93 GB** against
**141 GB** of HBM. The owned SM90 linear and MoE tasks are BF16-only. N4 can pass only on a reduced checkpoint
(fewer layers or experts) or with an EP split. Neither exists.

## 1. Environment (every step)

Run from the repo root of a clean checkout of `v41-mpk` on the node:

```sh
export W=~/projects/superinfer                       # checkout of branch v41-mpk, clean tree
export M=/data/models/DeepSeek-V4.1-Flash-1017      # same checkpoint as docs/boot-plan.md (compare.py refuses another revision)
export OUT=/data/boot/v41-mpk-$(date -u +%Y%m%dT%H%MZ); mkdir -p $OUT
export PY=$W/.venv/bin/python                        # CUDA torch in this venv
RUNTIME=$W/superinfer/mpk/runtime                    # build/install destination, not runtime configuration
cd $W && git rev-parse HEAD > $OUT/head.txt && git status --porcelain | tee $OUT/dirty.txt
```

Launcher facts and explicit options used below:

| Variable | Value | Read by |
|---|---|---|
| `SUPERINFER_RUN_GPU` | `1` | `tests/mpk/conftest.py`: without it every `gpu` test is skipped "needs a device" |
| `CUDA_VISIBLE_DEVICES` | `0` for MPK | MPK drives one device; `MPKEngineConfig.device` must be 0 (upstream pins device 0) |
| `--mpk-max-batch-size` | `1` | server CLI / `ServerArgs.mpk_max_batch_size`; the builder plans batch 1 |
| `--draft-tokens` | `0` | the DeepInfer S3 server; `lab/configs/s3_serve.yaml` sends `draft_tokens 0`, which DeepInfer otherwise answers with 400 |

## 2. N1 — node and native Mirage core (≈ 15 min, once per node)

```sh
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv | tee $OUT/gpus.csv
$PY -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(0))" | tee $OUT/torch.txt
# Native Mirage core, same upstream commit as the owned runtime (needs cmake, cython, cargo).
git clone -b mpk https://github.com/mirage-project/mirage ~/projects/mirage-mpk 2>/dev/null || true
cd ~/projects/mirage-mpk && git checkout 63af900000d8928a885f7af7889a3448621e18a9
git submodule update --init --recursive deps/cutlass deps/json deps/z3
$PY -m pip install -r requirements.txt && $PY -m pip install -e . -v
cp python/mirage/core.cpython-312-x86_64-linux-gnu.so $RUNTIME/_native/
mkdir -p $RUNTIME/_native/lib
cp build/abstract_subexpr/release/libabstract_subexpr.so build/formal_verifier/release/libformal_verifier.so $RUNTIME/_native/lib/
cp -a ~/projects/mirage-mpk/deps $RUNTIME/deps
$PY -m pip uninstall -y mirage-project && $PY -m pip install safetensors transformers cuda-python graphviz
cd $W
$PY -c "from superinfer.mpk.runtime import RUNTIME_ROOT; from superinfer.mpk.runtime.engine.model_runner import ModelRunner; print(RUNTIME_ROOT)" | tee $OUT/mirage-import.txt
```

| Pass | Abort (go to §8 Rollback) |
|---|---|
| `NVIDIA H200`, compute_cap `9.0`, ≈ 143771 MiB | any other GPU or capability |
| `torch.txt` ends `True (9, 0)` | CUDA unavailable |
| `mirage-import.txt` is a path under `superinfer/mpk/runtime/` | an import error, or a path outside the tree (the upstream package is still installed) |

## 3. N2 — device tests (GPU 0, ≈ 2 min)

```sh
CUDA_VISIBLE_DEVICES=0 SUPERINFER_RUN_GPU=1 timeout 10m $PY -m pytest -q -rxs -m gpu tests/mpk 2>&1 | tee $OUT/gpu-tests.txt
CUDA_VISIBLE_DEVICES=0 timeout 5m $PY -m pytest -q tests/mpk 2>&1 | tail -n1 | tee $OUT/cpu-tests.txt
```

Expected today: `test_v41_kernel_names.py` fails, and its message names the 7 op kinds without an SM90 task
(§5). `test_sparse_mla_decode_device_equals_reference` is xfailed with `NotImplementedError` for the 4 `v41_sm90_*`
tasks. The CPU line matches the count in `docs/reports/v41-mpk.md`.

| Pass | Abort |
|---|---|
| exactly the expected failure and xfail above | a Traceback before collection, or any other test failing: the branch is not what the report describes; stop |
| an XPASS on the attention test | not an abort: the device tasks landed. Record it and remove the xfail in the next round |

## 4. N3 — DeepInfer baseline on the same node (8 GPUs, cap 12 min)

Run `docs/boot-plan.md` S0, then its S3 server command with `--draft-tokens 0`. Keep the
server up and measure the S3 load through the lab, so the run carries `output_ids` for the verdict:

```sh
$PY lab/run.py lab/configs/s3_serve.yaml --backend serve --url http://127.0.0.1:30000 --out $OUT/lab | tee $OUT/s3-serve.txt
kill $(cat $OUT/server.pid); timeout 1m sh -c 'while kill -0 $(cat '$OUT'/server.pid) 2>/dev/null; do sleep 1; done'
```

Pass and abort conditions are the boot-plan S3 table. `s3-serve.txt` ends `COMPLETE` and names the run directory.
Exit 3 means the tree is dirty or the device is wrong; fix that, don't pass `--allow-dirty`.

## 5. N4 — MPK server (GPU 0, cap 10 min)

```sh
CUDA_VISIBLE_DEVICES=0 \
  $PY -m superinfer.server --engine mpk --model $M --max-model-len 4096 --port 30001 --log-format json \
  > $OUT/mpk-server.log 2>&1 &
echo $! > $OUT/mpk-server.pid
timeout 7m sh -c 'until curl -sf --noproxy "*" localhost:30001/health; do kill -0 $(cat '$OUT'/mpk-server.pid) || exit 1; sleep 5; done' \
  > $OUT/mpk-health.json; echo "health exit $?" | tee -a $OUT/mpk-health.json
tail -n 3 $OUT/mpk-server.log
```

The preflight runs before the tokenizer or any weight loads. Each failure is one line on stderr, then exit 1,
in this order:

1. `superinfer: checkpoint missing: $M/config.json ...`
2. `superinfer: checkpoint shard missing: $M/<shard> (k of n shards ... are absent)`
3. `superinfer: MPK V4.1: V41BUILD builder absent ...`
4. `superinfer: MPK V4.1: V41BUILD builder has no bind_runtime() (...); no runtime executes its GraphPlan yet (CR-V41SERVE-1)`

**Expected today: line 4, `health exit 1`.** Record the line verbatim and go to §8. Lines 1–3 mean the node or
the checkout is wrong; fix and rerun N4 only.

When a later branch passes preflight, the server builds the plan, binds the runtime, streams each tensor to the
device once, and logs one `event="mpk_weights_loaded"` record with `shards`, `tensors`, `bytes_read` and `seconds`.
Then continue:

```sh
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv | tee $OUT/mpk-mem-after-load.csv
curl -s localhost:30001/generate -H 'X-Request-Id: v41-mpk-1' \
  -d '{"input_ids": [0, 100, 200, 300], "sampling": {"max_new_tokens": 32, "temperature": 0}}' | tee $OUT/mpk-first.json
```

Expected first-token time: **no measured number exists.** The floor is arithmetic from the config and the
plan, not a measurement. One decode step at batch 1 reads every non-routed weight plus 6 of 384 routed
experts per layer. With the plan's BF16 tasks that is 31.43 GB, so at 4.8 TB/s a step takes at least
**6.5 ms**. With FP8 attention and FP4 experts it would be ≈ 11 GB, or ≈ 2.3 ms, but no SM90 task reads those
formats. The builder plans decode only, so if prefill runs the prompt one token per step, first-token time is
at least prompt_tokens × 6.5 ms: ≈ 26 ms for the 4-token request above, ≈ 13.3 s for the 2048-token S3 prompt.
Record the measured value and its ratio to this floor.

| Pass | Abort (kill the server, go to §8) |
|---|---|
| `/health` 200 within 7 min | not ready in 7 min; the process exits; `Traceback` in `mpk-server.log` |
| `memory.used` on GPU 0 ≤ 0.85 × 141 GB | `CUDA out of memory`, or a weight-load failure (1102.93 GB BF16 cannot fit one H200) |
| `mpk-first.json` has 32 `output_ids` | fewer than 32 ids, an error body, or NaN logprobs |

## 6. N5 — MPK S3 and the verdict (GPU 0, cap 12 min)

Only after N4 passes:

```sh
$PY lab/run.py lab/configs/s3_mpk.yaml --backend serve --url http://127.0.0.1:30001 --out $OUT/lab | tee $OUT/s3-mpk.txt
kill $(cat $OUT/mpk-server.pid)
$PY lab/compare.py --rows serve,mpk $OUT/lab/s3_serve-* $OUT/lab/s3_mpk-* | tee $OUT/verdict.txt
```

`verdict.txt` ends in `KEEP` or `STOP`. The rule (`lab/rules.py` `_mpk_verdict`): `KEEP` only if MPK's p95
inter-token latency is ≤ 0.80 × DeepInfer's on this node **and** the first 32 output ids of every paired
request are identical. Anything else is `STOP`. `compare.py` exits 3 and names the field if the two runs
differ in load, model revision, driver or node; that is a setup error, not a verdict. The `ref` row (vLLM/SGLang)
is optional, and no command in this repo produces it.

| Pass | Abort |
|---|---|
| `s3-mpk.txt` ends `COMPLETE`, every run returned 256 tokens | a run with fewer than 256 tokens, or an engine error (lab exit 2) |
| `verdict.txt` prints one table and `KEEP` or `STOP` | exit 3 (refused): record the field it names |

## 7. What to record

Copy all of `$OUT` off the node. The files that decide the round:

1. `head.txt`, `dirty.txt` (must be empty), `gpus.csv`, `torch.txt`, `mirage-import.txt`.
2. `gpu-tests.txt`: the failing test's message, which lists the missing op kinds, and the xfail reason.
3. `s3-serve.txt` and its run directory (`records.jsonl`, `summary.json`): the DeepInfer baseline numbers.
4. `mpk-server.log`: the preflight line verbatim, with the exit status from `mpk-health.json`. If it served,
   also the `mpk_weights_loaded` record, seconds to `/health` 200, `mpk-mem-after-load.csv`, `mpk-first.json`,
   the first-token time and its ratio to the 6.5 ms/step floor.
5. `s3-mpk.txt` and `verdict.txt`, if reached.

## 8. Rollback (≈ 3 min)

```sh
pkill -f 'superinfer.server|lab/run.py' || true
tar czf /tmp/v41-mpk-results.tgz -C $(dirname $OUT) $(basename $OUT)
```

Then follow `docs/boot-plan.md` Rollback for the checkpoint and the node clean check.

## 9. Contracts the steps rely on (no commands)

### Builder (V41BUILD): `superinfer/mpk/builders/deepseek_v4_1.py`

`build_v41_graph(cfg, *, batch=1, seq_len, max_new, dtype="bf16", device="cpu", include_mtp=False,
attention_impl=None, argmax_tasks=1) -> GraphPlan`. A plain dataclass, built with no torch, Mirage or CUDA
import. CPU view of the plan:

```sh
.venv/bin/python -m superinfer.mpk.builders.deepseek_v4_1 \
  --config tests/server/models/checkpoints/deepseek_v4_1/config.json --seq-len 2048 --max-new 256 --print-plan
```

`attention_impl` is a callable `(AttentionSpec) -> list[PlanOp]`. An explicit argument wins. Otherwise the
builder uses `sparse_attention`, the adapter over V41INDEX's `sparse_mla_decode.plan` at compressed-KV page 64,
whenever `builders/v41_attention.py` is present. It uses `dense_attention` (Mirage paged attention over the
full context) only when that module is absent.

### Sparse attention (V41INDEX): `superinfer/mpk/builders/v41_attention.py`

```python
# build time: no device calls
sparse_mla_decode.plan(shape, *, layer, batch, context_len, page_size) -> list[dict]
#   keys: op, kernel, grid, shapes, dtype, read_bytes (+ index_k_layer on index_logits)
# run time
sparse_mla_decode(shape, layer, q, kv_cache, page_table, lengths, *, index_q=None, index_weights=None,
                  index_k=None, window_cache=None, window_indices=None, window_lengths=None, attn_sink=None,
                  executor="cpu")  # "cpu" | "reference" | "device"; "device" raises NotImplementedError today
```

Layers with `compress_ratios[layer] > 0` (38 of 40) run `index_logits` → `index_topk` → `attend_split` →
`attend_merge`. Ratio-0 layers attend over the 128-token window only. The 4 tasks are
`v41_sm90_index_logits_fp8`, `v41_sm90_index_topk_merge`, `v41_sm90_sparse_mla_split` and
`v41_sm90_sparse_mla_merge`. None has a header yet. Their numerics are fixed by the numpy tiles.

### Serve (V41SERVE): `superinfer/engine/mpk.py`, `superinfer/engine/_mpk_v41.py`

`MPKEngine.execute_step(list[RequestState]) -> list[TokenDelta]` is the batch boundary. Greedy sampling happens
in the engine, per request. A per-request `step()` backend (the owned qwen3 `_MirageBackend`) runs through
`_StepAdapter`. The V4.1 backend needs `bind_runtime(plan, *, device, max_batch_size, max_model_len) -> runner`
from the builder (CR-V41SERVE-1). Until that exists it refuses with N4's line 4.

## MPKBIND — GPU-only paths of `bind_runtime` (not run; no device was available)

`superinfer/mpk/builders/bind.py` binds the plan. On CPU it always gives `FakeRuntime`; every CPU claim is checked
by `tests/mpk/test_bind.py`. `MirageRuntime` has run on no device. It refuses in one line, in this order:

1. plan parameter bytes > 0.85 × `torch.cuda.get_device_properties(N).total_memory`. The full V4.1 BF16 plan is
   1102.93 GB, so this is the expected single-H200 outcome.
2. any plan op without an SM90 task (`plan.missing`, the 7 op kinds of §3).
3. a fully resolved plan: the PersistentKernel wiring is not written (marked `GPU-ONLY` in `bind.py`). It is to
   be written in a device session, not guessed.

After MPKWEIGHT merges, N4's expected line 4 is no longer "no bind_runtime()". It is refusal 1 above:
`superinfer: MPK V4.1: Mirage runtime: plan parameters 1102.93 GB exceed 0.85 x cuda:0 memory <total> GB; ...`.
Before MPKWEIGHT merges, it is `MPK V4.1: checkpoint mapper absent (superinfer/mpk/builders/weights.py ...)`.

Commands, run from §1's environment on GPU 0:

```sh
# G1: auto selection on the device. Expect refusal 1 with both numbers; record the line.
CUDA_VISIBLE_DEVICES=0 $PY -c "import json; from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph as b; \
from superinfer.mpk.builders.bind import bind_runtime as r; p = b(json.load(open('$M/config.json')), seq_len=2048, max_new=256); \
r(p, device='auto', max_batch_size=1, max_model_len=4096)" 2>&1 | tail -n1 | tee $OUT/bind-auto.txt
# G2: the device test run of the bind tests. The auto branch of test 3 asserts Mirage's refusal.
CUDA_VISIBLE_DEVICES=0 SUPERINFER_RUN_GPU=1 $PY -m pytest -q tests/mpk/test_bind.py 2>&1 | tail -n1 | tee $OUT/bind-tests.txt
# G3: a reduced plan (I-2 synthetic checkpoint, MPKWEIGHT). Passes refusal 1, expect refusal 2 naming the 7 op kinds.
$PY -m superinfer.mpk.builders.weights --synthetic $OUT/syn --layers 2 --experts 8 --seed 0
CUDA_VISIBLE_DEVICES=0 SUPERINFER_MPK_RUNTIME=mirage $PY -m superinfer.server --engine mpk --model $OUT/syn \
  --max-model-len 512 --port 30002 2>&1 | tail -n1 | tee $OUT/bind-reduced.txt
# G4: the serving path on the node with the device runtime forced off. Must reach /health 200.
SUPERINFER_MPK_RUNTIME=fake $PY -m superinfer.server --engine mpk --model $OUT/syn --max-model-len 512 --port 30002 &
```

| Pass | Abort |
|---|---|
| G1/G3 print one line naming the refusal and its numbers or op kinds | a Traceback, `CUDA out of memory`, or any weight read before refusal 1 |
| G2 `3 passed` | a skip or failure |
| G4 `/health` 200 and `/generate` returns ids | the server falls back silently in G3 (it must never print `runtime: fake` there) |

## 10. Interfaces between MPKBIND, MPKWEIGHT and MPKLOGCMP (lead-owned)

Decided by the lead on 2026-10-25. Where a brief disagrees, this section wins. MPKLOGCMP rewrites §0–§9 into the
operator sheet and keeps this section verbatim at the end. A change here goes through the lead, not a worker.

### I-1 Runtime binding (MPKBIND)

```python
# superinfer/mpk/builders/bind.py; torch and Mirage imported inside functions only
bind_runtime(plan: GraphPlan, *, device: int | str = "auto", max_batch_size: int, max_model_len: int,
             runtime_root: Path | None = None, weights: ParameterMap | None = None, seed: int = 0) -> BoundRuntime
```

`superinfer.engine._mpk_v41.require_builder` resolves `bind_runtime` from `superinfer.mpk.builders.bind`, not
from `deepseek_v4_1.py`. `BoundRuntime` is the runner protocol already called by `_mpk_v41.V41Backend`, plus two
methods:

| method | contract |
|---|---|
| `load_weight(name, dtype, shape, data: memoryview) -> None` | one copy to the device; a name absent from `weights` raises naming it |
| `prefill(slot, input_ids) -> row[vocab]` | float32 logits; numpy on fake, torch on mirage |
| `decode(slots, token_ids, positions) -> rows` | aligned with `slots` |
| `free(slot)`, `close()` | as today |
| `run_decode(token_ids: list[int]) -> list[int]` | greedy argmax of one `decode` over slots `0..n-1`, positions taken from the runtime's own count |
| `metrics() -> dict` | the I-3 fields below, always all keys present |

Selection is `device="auto"`. It means `MirageRuntime` only if `torch.cuda.is_available()` and
`superinfer.mpk.runtime` imports its native core; otherwise `FakeRuntime`. Setting `SUPERINFER_MPK_RUNTIME=fake|mirage`
forces one. A forced `mirage` that cannot start raises; it never falls back to fake.

`MirageRuntime` refuses before any weight is read when the plan's parameter bytes exceed 0.85 × the device's
`total_memory`. The refusal is one line naming both numbers. The full V4.1 BF16 plan is 1102.93 GB against
141 GB, so this refusal is the expected single-device outcome until an EP split exists.

`FakeRuntime` is deterministic in `(seed, input ids, position)`, takes vocab and shapes from the plan, and runs
on CPU in seconds for the synthetic checkpoint in I-2. Its timings are wall clock of CPU arithmetic. Every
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
| `mpk_runtime_bound` | `runtime` (`mirage`/`fake`), `device`, `plan_ops`, `plan_param_bytes`, `kernels` {op name: kernel name} |
| `mpk_weights_loaded` | `shards`, `tensors`, `bytes_read`, `seconds` (exists today) |
| `mpk_step` | `step`, `request_ids`, `token_ids`, `positions`, `latency_us`, `peak_hbm_bytes` (null on fake) |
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
| `run` | `model` {path, revision, config_sha256}, `commit` {sha, dirty}, `engine` (`deepinfer`/`mpk`/`ref`), `runtime` (`deepinfer`/`mirage`/`fake`/`external`), `load` {config_sha256, batch, input_len, output_len, repetitions, seed}, `device` {name, cc, count} or `cpu`, `start` |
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
- **`pending device`:** a cell reads `pending device` when its run has `runtime: fake`, `device: cpu` or a null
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

`--dry-run` needs no GPU. It generates the I-2 synthetic checkpoint into the run directory and runs step 3 for
real on `FakeRuntime`: the server starts, tokens come out through `/generate`, and `run.jsonl` appears. Steps 2
and 4 are recorded as `pending device`, and the comparison prints its table with `pending device` cells. Exit 0.

### Merge order and test rule

Merge order is MPKWEIGHT, then MPKBIND, then MPKLOGCMP. A merge must not lower the passing count of
`.venv/bin/python -m pytest -q tests`, delete an assertion without a replacement that checks the new contract,
or add a skip. The `unbound GraphPlan` case in `tests/mpk/test_missing_checkpoint.py` may go only together with
the MPKBIND test that the engine starts on `FakeRuntime`.
