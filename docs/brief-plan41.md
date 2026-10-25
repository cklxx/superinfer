# Brief — blocker 6: the plan does not compute V4.1 yet

Owner: cc-PLAN. Branch `v41-plan`, cut from `lead3` at `c0aa01d`. Work only in this worktree.
No mocks, no fake runtimes, the word `fake` must not appear in `superinfer/`. Never weaken a test.
Never download the checkpoint. No GPU on this box: mark device steps and record the command.

## Why this brief exists

`docs/boot-execution.md` blocker 6: `superinfer/mpk/builders/deepseek_v4_1.py` `_UNMODELED` and
`_UNMODELED_SPARSE` name config features the plan emits no ops for. On the sparse path the three left are:

1. `hc_mult` — hyper-connections: the residual stream is `hc_mult` copies mixed by Sinkhorn. The plan keeps one stream.
2. `engram_layer_ids` — Engram n-gram embedding lookups are not emitted.
3. `candidate_topk_blocks` — the indexer scores every valid token; the candidate-block restriction is not modelled.

`quantization_config` is packed-w's (`MPK loader keeps FP8/FP4 packed per rank`). Do not touch it.

G1's rule does not move: `wire --coverage` must still print
`{"ops": <n>, "wired": <n>, "unwired": {}, "plan_gaps": {}, "refused": null}` with `n` ≥ 901, and
`tests/mpk/test_wire.py` must stay green.

## Steps, in this order. One commit each, named after what it decides.

1. Read the config with `PYTHONPATH=. .venv/bin/python -c` and print, for the fixture config, the real values:
   `hc_mult`, `engram_layer_ids`, `index_topk`, `candidate_topk_blocks` (or the name the config uses).
   Commit the finding as `docs/plan41-values.md`: five lines, one per feature, with the value and the layer ids.
2. Hyper-connections: emit the real ops. Sinkhorn mixes `hc_mult` residual copies per layer. The mixing is elementwise
   over hidden, so it needs no new SM90 task — reuse the elementwise/elementwise-mul task the plan already wires.
   If it truly needs a task that does not exist, say so in one line with the task name and stop that step.
3. Engram: emit the lookup as a gather over the embedding table with the n-gram hash, on the layers in
   `engram_layer_ids`. Reuse `embed_layer` if the hashing can be done on the host, else record the refusal by name.
4. Candidate-block restriction: emit the per-token block mask the indexer reads, and make the refusal message name
   the block size when the mask cannot be built.
5. Remove each key from `_UNMODELED_SPARSE` only when a real op exists for it and a test proves it. Leave a key in
   place with its one-line reason when it stays unmodelled. Do not delete a reason to make a count look good.
6. Tests: `tests/mpk/test_plan41.py`. One test per feature: the op is in the plan, its inputs have producers
   (`plan_gaps` empty), and `resolve` maps it. Assert the op count rise by the arithmetic you expect, not by a
   literal you copied from a previous run.
7. Run `.venv/bin/python -m pytest -q -m portable` and `bash scripts/gate.sh`. Both must stay green.

## Report

Write `docs/plan41-summary.md`, at most twelve lines: which keys left `_UNMODELED_SPARSE`, which stayed and why,
the new op count from `wire --coverage`, the test counts, and the one-line commands to reproduce each.
Commit it. Do not push. Do not merge. Do not edit `main`.
