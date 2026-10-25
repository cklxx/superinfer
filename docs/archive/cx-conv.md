# CX-CONV convergence report

2026-10-25; branch `cx-conv`; production baseline `e37b28f`.
All six requested artifacts are present. Production source is unchanged; no cleanup
plan item was executed, no feature added, and no code deleted. This is an interface
freeze and handoff, not evidence of native model/GPU execution.

**Acceptance limit:** the required full gate is not green. It already failed five
toxicity source-anchor tests before any edit, and the final run has exactly the same
five failing IDs. The brief permits only documents and the guard, so this round does
not repair `bench/tox/model.py` or its engine-source anchors. No failures were skipped,
xfail-marked or hidden. The new interface guard and its adversarial checks pass.

## Census

| Scope | Contracts | Keep | Merge | Hide | Delete |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every owned public declaration under `superinfer/` | 490 | 210 | 3 | 274 | 3 |
| Top-level `lab/` Experiment package | 94 | 23 | 0 | 70 | 1 |
| Consumed native engine roots and type/base closure | 197 | 197 | 0 | 0 | 0 |
| **Total** | **781** | **430** | **3** | **344** | **4** |

These are qualified source contracts, using the exact counting convention in
[interface-census.md](../interface-census.md). Class fields, constructor parameters and
enum members are frozen within class signatures; methods count separately. Package
aliases and optional Triton definitions count. Native roots include explicitly consumed
private hooks and `.pyi` bindings; they are not newly approved Surface imports.

[interface-surface.yaml](../interface-surface.yaml) separates the **430 keep** entries
from **351 exact-signature debt** entries. Existing debt is not silently treated as
kept and cannot acquire an undeclared member. This preserves today's source while the
integrator performs the future retirements. Its header states the requested rule:
a new interface must delete at least two existing ones or it is refused. The guard
checks the committed declaration set; reviewed manifest amendments enforce the exchange
rule across revisions rather than pretending a snapshot test grants approval.

## Guard evidence: deliberately broken tree, then restored tree

Environment created locally as required:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-server.txt
```

The three mutations below were applied individually, exercised through the real guard,
and restored byte-for-byte in `finally` blocks. The production diff is empty afterward.
Command for each broken tree:

```bash
.venv/bin/pytest -q --tb=short tests/server/test_interface_freeze.py::test_interface_freeze
```

**Added symbol, exit 1:** append to `superinfer/engine/base.py`:

```python
def convergence_probe_public_symbol() -> None:
    pass
```

Pasted diagnostic/output:

```text
E   AssertionError:
E     undeclared public symbol: superinfer.engine.base.convergence_probe_public_symbol
1 failed, 1 warning in 0.90s
```

**Changed signature, exit 1:** add keyword-only `force: bool = False` to
`Engine.abort`; no body or manifest alteration:

```text
E   AssertionError:
E     changed signature: superinfer.engine.base.Engine.abort
E       declared: async def (self, request_id: str) -> bool
E       actual: async def (self, request_id: str, *, force: bool=False) -> bool
1 failed, 1 warning in 0.91s
```

**Vanished symbol, exit 1:** temporarily rename the unused `WorkerCommand` alias to
`_WorkerCommand` in `engine/ipc.py`:

```text
E   AssertionError:
E     vanished declared symbol: superinfer.engine.ipc.WorkerCommand
1 failed, 1 warning in 0.92s
```

**Real restored tree, exit 0:**

```text
$ .venv/bin/pytest -q tests/server/test_interface_freeze.py
11 passed, 1 warning in 1.27s
```

The eleven cases include the real-tree freeze plus mutation rejection, optional
classes/methods, schema/default/async/property changes, new modules, local private-base
inheritance, package exports, annotated instance state, native attribute imports,
explicit export lists, positional/keyword conventions, generators/type aliases,
private dataclass constructor fields, source-loader selection and census/count agreement.
There are no GPU imports in the source scanner. Reflective runtime APIs, behavior of
third-party decorators and device/native ABI correctness remain outside its stated scope.

The review caught two real guard defects before final acceptance: the indexer loads a
private `_ENGINE_NAMES` selection tuple instead of importing the native module, and
private fields of lab dataclasses still participate in their public constructors. The
final guard freezes source-loader metadata and those constructor fields, with regressions.

## Full gate comparison

The exact command was `bash scripts/gate.sh`, selecting the local `.venv/bin/python`.
Both runs imported **54 modules** and printed the same **8 routes**. Both exited **1**.

```text
Baseline, before any edits:
5 failed, 1070 passed, 142 skipped, 1 warning in 40.17s

Final tree:
5 failed, 1081 passed, 142 skipped, 1 warning in 38.39s
```

The failing-ID sets are identical:

```text
tests/server/bench/test_toxicity.py::test_every_call_site_resolves_to_its_anchor
tests/server/bench/test_toxicity.py::test_calls_and_launches_per_step
tests/server/bench/test_toxicity.py::test_dense_torch_indexer_scales_with_max_model_len_not_context
tests/server/bench/test_toxicity.py::test_routed_expert_bytes_follow_the_touched_experts
tests/server/bench/test_toxicity.py::test_static_cli_writes_the_artifact
```

`bench/tox/model.py:239` cannot find these old anchors in
`deepinfer/model_executor/models/v4_modules/index_attn.py`:

```text
return deep_gemm.fp8_fp4_paged_mqa_logits(
return torch_candidate_mqa_logits(  [after def _compute_decode_p_sum(]
```

This is baseline source/model drift, not an interface-freeze regression or infrastructure
failure. The new suite adds **11 passing tests**, from 1,070 to 1,081; 142 skips are
unchanged. The Starlette/AnyIO deprecation warning is also present in both runs.
No H200, CUDA numerical, native PD or production MPK claim follows from these results.
Raw logs for this run are `/tmp/cx-conv-{gate-before,gate-after,added-symbol,changed-signature,vanished-symbol,guard-pass}.log`;
relevant output is pasted here so the evidence does not depend on temporary-file retention.

## Ordered handoff and the awkward noun

[convergence-plan.md](../convergence-plan.md) contains nine ordered, unexecuted items,
with exact owned-symbol selectors, files, focused acceptance plus the full gate, and
mechanical/review labels. Items 1–8 partition all 351 debt symbols exactly once:
4 delete, 344 hide, 3 merge. Item 9 is a separately reviewed correction to existing
kept wire/text contracts, not authorization for a new interface.

Estimated work: **6,500 changed LOC**, comprising 5,850 for items 1–8 and 650 for the
conditional design item. The current manifest/census retirement alone is a measured
**2,539-line floor**, not an estimate of code saved. First repair the unrelated baseline
gate under its owning work item; every subsequent convergence item must keep it green.

The model's awkward fit is **observability**: `ObservedEngine`, `RequestObservation`
and stage logging cross Surface and Engine. **Refuse a seventh noun.** Keep telemetry
as private Request path decoration over neutral values, with no admission decisions or
second engine protocol. The six-noun page also openly records current backward imports
from text code into `server.protocol` and the Surface's DeepInfer-name capability branch;
this round documents those violations rather than claiming they are repaired.

[mpk-inside-the-seam.md](../mpk-inside-the-seam.md) pins the existing five-operation
private backend and `_Step`/factory signatures, keeps the seven Engine methods plus
`info`, and describes future private capability data. MPK still refuses production
startup without a verified backend. It may never add routes/request fields, call
Surface, or expose Mirage types. Compiled sampling and upstream deferred reclamation
remain explicit constraints, not delivered capabilities.

## Files and closeout

| Added file | Lines |
| --- | ---: |
| `docs/convergence.md` | 33 |
| `docs/interface-census.md` | 976 |
| `docs/interface-surface.yaml` | 5316 |
| `tests/server/test_interface_freeze.py` | 388 |
| `docs/convergence-plan.md` | 198 |
| `docs/mpk-inside-the-seam.md` | 73 |
| `docs/reports/convergence.md` | 48 |
| `docs/reports/cx-conv.md` | 196 |

`git diff --check` passes. `git diff --exit-code -- superinfer deepinfer lab scripts bench`
passes after mutation restoration. The branch is committed locally without pushing,
merging, rebasing or changing vendor pins. The worktree-local virtual environment is
ignored and is not part of the commit.

Required reading used current source plus architecture/internal-API/orthogonality,
OKR/program-lead, V1–V4 and all three review reports. `docs/verify/V5.md` does not exist
in this checkout; `brief-verify-V5.md` is an instruction, not a verification result.
Older claims of missing lifecycle logging or alternate-table vocabulary are not repeated
as current defects where this tree already has the implementation.
