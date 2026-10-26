# cx-ranks deduplication

Compared original `cx-ranks` commit `1243407654151b4a274c991056c75b68368ef468`
with `main` at `3e1acef5c3d5c08d077a39958ad7395ae6a84a6c`, which includes
lead3's `393ce50594fe83fc95f0d5ac82b59639e8acefc8`. Evidence below uses line
numbers at that main commit, retrievable with `git show <commit>:<file> | nl -ba`.

`git rebase main` reported seven conflicted files (marked below). The redundant
commit was dropped with `git rebase --skip`; `cx-ranks` now equals that main
commit. Fresh branch `cx-ranks-2` starts there and retains only the CPU-only
pipeline binder guard, its regression test, and this comparison.

| Original changed file | Conflict | Main evidence and disposition |
| --- | --- | --- |
| `docs/launch-n-summary.md` | No | Line 9 already documents the TP/EP meaning of `--mpk-ranks` and the separate `--mpk-pipeline-ranks` CPU tool. Covered; discard the alternate CLI and planner documentation. |
| `superinfer/engine/_mpk_ranks.py` | Yes | Lines 100-104 bind each child with `device="cpu"`; 344-359 cut by `config.pipeline_ranks`. Covered. Extra environment checks in the old patch are unnecessary for automatic GPU discovery because this path explicitly selects CPU. A forced adapter override still reaches the binder, addressed below. |
| `superinfer/engine/_mpk_v41.py` | Yes | Lines 124-135 pass `world=config.ranks` to the binder and translate shard errors. Covered. Old `V41LaunchPlan`/`plan_checkpoint` inspection APIs are additional scaffolding, not missing routing. The old unconditional multi-rank startup refusal would break main's working CPU TP runtime; discard it. |
| `superinfer/engine/mpk.py` | Yes | Lines 40-42 separate the rank counts; 145-160 select the pipeline backend only for `pipeline_ranks > 1`; 219-226 validate/exclude incompatible counts. Covered. Old `build_plan()` and preflight topology validation are additional APIs/timing changes; main already rejects uneven cuts at startup (`tests/mpk/test_tp_ranks.py:57-62`). Do not port them. |
| `superinfer/mpk/builders/bind.py` | No | Lines 129-170 already route/refuse TP worlds. **One missing policy:** lines 122-126 reject pipeline shards only when `runs_shards` is absent/false, regardless of `binder.accelerators`. Lines 150-152 let a forced adapter override even `device="cpu"`. Retain only the accelerator guard and name main's `--mpk-pipeline-ranks` in its refusal. |
| `superinfer/mpk/builders/packed_measure.py` | Yes | Line 91 already names `--mpk-pipeline-ranks`. Covered; discard alternate flag wording. |
| `superinfer/mpk/builders/tp_shard.py` | No | Lines 68-84 already expose `world`, the rank plan, expert ownership and collectives. Old `rank_layout` just returned `(world, world, world)`; no missing sharding behavior. Existing width/ownership tests are in `tests/mpk/test_tp_shard.py:79-104`. Discard the redundant property. |
| `superinfer/server/args.py` | Yes | Lines 97-100 define both main flags; 199-205 validate counts and exclusivity. Covered; discard the alternate `--mpk-pipeline` flag. |
| `superinfer/server/launch.py` | Yes | Lines 182-190 forward both counts independently. Covered; keep main. |
| `tests/mpk/test_rank_launch.py` | No (new file) | Main's `tests/mpk/test_tp_ranks.py:29-69` already checks CLI-to-TP-runtime routing, HTTP token equality, device refusal, uneven splits and flag exclusivity. `tests/mpk/test_tp_shard.py:79-104,126-158` checks actual rank widths, experts, collectives and reconstruction. Planner-specific assertions and early-refusal timing depended on the discarded APIs. Discard this file; retain only CPU-only binder policy coverage in the existing test below. |
| `tests/mpk/test_ranks.py` | Yes | Lines 191-230 already use the separate pipeline flag for HTTP and batch tests. Covered. Extend the device refusal test at 105-114 to check explicit and environment-forced device selection, both with and without advertised shard support. |

The working TP path is also explicit in `superinfer/mpk/adapters/cpu/__init__.py:34-40`
and `superinfer/mpk/adapters/cpu/runtime.py:273-289`: `world > 1` builds a
`CPUGroupRuntime` from `tp_shards`. No replacement planner or launcher is needed.

Before editing, searched main for `mpk_ranks`, `rank_layout`, `V41LaunchPlan`,
`plan_checkpoint`, `build_plan`, `_refuse_shard`, `runs_shards`, CPU-only refusal
wording, and the regression test name. The binder helper already exists and is
extended in place.

The existing Mirage adapter is already refused on main because it lacks shard
support. This is a policy gap, not evidence that main currently runs a GPU
pipeline. The regression test advertises shard support temporarily and makes
availability checks fail: main reaches that check instead of enforcing CPU-only.
Without advertised support, main refuses but does not name the CPU-only tool.
All four regression cases failed against main's production code and passed with
the four-line guard. No device runtime is bound.

Validation: targeted regression test: **4 passed, 15 deselected, 1 warning**.
Full CPU suite command:

```sh
PATH=/home/ckl/projects/superinfer/.venv/bin:$PATH \
PY=/home/ckl/projects/superinfer/.venv/bin/python \
CUDA_VISIBLE_DEVICES='' TMPDIR=/data/cx-ranks-dedupe-tmp pytest tests -q
```

Tail: **258 passed, 98 skipped, 2 warnings in 202.43s (0:03:22)**.
`git diff --check` also passed. No GPU execution or performance claim.
