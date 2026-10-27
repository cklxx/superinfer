# NOFAKE — the fake runtime deleted, a real CPU adapter in its place (branch `no-fake`)

Brief: `docs/archive/brief-nofake.md`. Base `33afcb2`. Not pushed, not merged. Run on 2026-10-26, on a CPU-only host.

## Acceptance

| check | result |
|---|---|
| `grep -rni "fake" superinfer/ tests/ --include=*.py \| wc -l` | `0` |
| `.venv/bin/python -m pytest -q tests` | `86 passed, 21 skipped` (every skip says it needs a device or CUDA) |
| `python -m superinfer.server --engine mpk --model <synthetic 4-layer>` | 200 with ids, `mpk_runtime_bound runtime="cpu" device="cpu"` |
| `bash scripts/run-v41-mpk.sh --dry-run` | exit 0; `STEP mpk ... PASS` (32 ids, S3 load on the CPU adapter, 80 s), `VERDICT: pending device` |

The server command, exactly as run. Port 30001 was held by another session's server (worktree MPKPORT), so I used 30011:

```sh
.venv/bin/python -m superinfer.mpk.builders.weights --synthetic /tmp/nf-tiny --layers 4 --tiny
.venv/bin/python -m superinfer.server --engine mpk --model /tmp/nf-tiny --port 30011 &
curl -X POST localhost:30011/generate -H 'X-Request-Id: nofake' -d '{"input_ids":[7,8,9],"sampling":{"max_new_tokens":6}}'
{"request_id":"nofake","output_ids":[6307,120,28541,23673,7144,20489],...,"finish_reason":"length",...}   # HTTP 200, twice, identical
# input_ids [1000,2000,9] (same last token, different context): [11284,13187,30505,22654,4822,6924]
```

## What changed, by commit

1. `a1c7feb` adds `weights --synthetic --tiny`. At release widths, `embed` and `head` are zero file holes, so any real forward returns id 0
   for every prompt. Tiny mode uses small widths (`weights.TINY_WIDTHS`: hidden 256, vocab 32,768) and writes every tensor seeded random.
2. `51003eb` adds `superinfer/mpk/adapters/cpu/runtime.py`, a `CPURuntime(BoundRuntime)` that runs the plan op by op with torch:
   - embedding gather, RMSNorm, BF16 linears (grouped for the o_groups Wv), and silu·mul (swiglu_limit on the routed experts);
   - router top-k using the config's scoring function plus the noaux_tc bias, then per-expert w13/w2 and combine;
   - split-KV attention over the slot's KV pages, merged by LSE, with RoPE (yarn) and its conjugate.

   Weights fuse through `wire.fuse_weights`, the same fusion the device uses. An op without CPU maths, or an input no plan op produces,
   is refused at bind time and the error names the op.
3. `1e8cf3d` deletes `FakeRuntime`, `_plan_digest` and the `seed` argument from `builders/bind.py`:
   - `device="auto"` binds Mirage when torch sees CUDA and the CPU adapter when it doesn't.
   - A CUDA node whose Mirage can't start is refused, not quietly run on the CPU.
   - No torch is refused in one line. `SUPERINFER_MPK_RUNTIME` now takes `cpu|mirage`.

   The engine passes `config.json` to the runtime and drops a dead branch for unmapped plan ops.
4. `1c640c6` updates run logs, the schema and `lab/compare`/`lab/optimise` to use `runtime: cpu`, which reads as `pending device`.
   The synthetic lab fixtures move to `synthetic_s3_runs`.
5. `2d76d4a` makes tiny configs say `tokenizer_compatibility: native`. Without it the server refuses the tiny tokenizer.
6. `e39410f` refuses out-of-vocab prompt ids in `V41Backend.submit` (400; the engine stays ready). The deleted runtime took
   ids mod vocab, so nothing ever checked. Raised inside a step, the error left the engine not-ready. The tiny vocab covers the
   lab load's ids (1000..30000).
7. `1e04b01` gives the CPU adapter a torch-free `BINDER` in lead3's `port.RuntimeBinder` shape and registers the `portable` marker.
8. `333e291` moves the dry run to the CPU adapter over the tiny checkpoint. It used to force `SUPERINFER_MPK_RUNTIME=fake`, which
   no longer exists.
9. `9ea870f` fixes the doc lines that said the fake path proved something (list in the commit message).
10. `64969fe` initialises the tiny checkpoint like a model: norm weights near 1, matrices at std 1/sqrt(fan_in). At N(0, 0.02),
    attention added about 2% to the residual and `[9]` and `[7,8,9]` gave the same ids. The test now requires three prompts
    ending in the same token to give three different sequences.

## Tests

Tests deleted because they only existed for the fake:
- `tests/mpk/test_bind.py` asserted `runtime == "fake"`, checked that the invented ids moved with `seed`, and ran on a 4×2 stub checkpoint.
- `stub_weights` and `payload_bytes` in `tests/mpk/_checkpoint.py`; `test_bind.py` was their only user.

New: `tests/mpk/test_cpu_runtime.py` has four black-box tests:
- ids follow the prompt and its context, and repeat across runs;
- an op the CPU adapter can't run (`index_logits` on a compressed layer) is refused by name;
- `MPKEngine.start` refuses in one line when torch is absent;
- no `.py` file under `superinfer/` or `tests/` contains the word.

`tests/mpk/test_serve_path.py` keeps every HTTP and engine case. Its expected ids now come from the same plan on a separate CPU
runtime instead of the fake's digest formula. For the eos case, it scales one head row exactly in BF16 so that a known prompt's
first greedy id is eos.

Checked by hand but not added as tests (the brief caps them at four):
- the router against `v41_moe.route_tokens` over 50 random routings;
- paged split/merge attention against a direct softmax, across a page boundary and several tiles;
- the context assertion fails if attention is cut to the current row.

## Not done or open

- **Device steps, not run (no device here).** These need a device and are recorded, not guessed:
  - `CUDA_VISIBLE_DEVICES=0 SUPERINFER_RUN_GPU=1 .venv/bin/python -m pytest -q tests/mpk` on an SM90 node;
  - the §7 G1–G4 commands in `docs/mpk-v41-run.md`.

  On a CUDA node, `device=auto` must now bind Mirage or refuse. It must never print `runtime: cpu` unless forced.
- **Compressed (sparse) layers can't run on any runtime.** `index_logits` reads index keys and an index query that no plan op
  produces (there is no indexer projection in the plan), so the CPU adapter refuses them by name. `--tiny` makes every main
  layer dense for this reason. The release-width synthetic checkpoint with 3+ layers is refused.
- **The CPU adapter runs the plan, not V4.1.** It runs exactly the plan's ops. Whatever the plan leaves out is absent here too:
  - hyper-connections, attention sinks, `kv_norm` and the per-head q norm;
  - the compressor and indexer.

  The KV row is stored inside `attend_split`, because the plan has no KV-store op. Its ids are therefore not DeepSeek-V4.1's.
- **lead3 merge.** lead3 (CR-MPKRT-2, `superinfer/mpk/port.py`) is not merged, per instructions. The lead integrates it on a
  separate branch: routing `bind_runtime` through `port.select` (CUDA picks a cuda adapter or refuses; no CUDA picks the first
  adapter with `accelerators == ()`) and passing `config=`.
- **Other fakes outside the brief.** `lab/backends.py`'s `FakeBackend` (the lab `--dry-run` harness) is a separate synthetic
  backend and is left alone. Dated history (cost-ledger, `docs/verify/`, `docs/archive/`, `docs/reports/`, past briefs) still
  says what it said then.
