# Ordered convergence work for the integrator

This is a later-work queue. **None of its renames, merges or deletions is performed by
CX-CONV.** The current names and signatures remain protected, including the explicitly
enumerated migration debt. Source takes precedence over older architecture/review prose.

Start only after the unrelated baseline gate failures recorded in
[the CX-CONV report](reports/cx-conv.md) have been repaired by their owner: this checkout's
initial `scripts/gate.sh` had five failures in `tests/server/bench/test_toxicity.py`.
The convergence documentation does not turn that baseline into a passing gate. The missing
`docs/verify/V5.md` is also not evidence of a successful check.

## Ownership and the acceptance rule

The exact owned symbol lists are the `debt` rows of
[interface-surface.yaml](interface-surface.yaml), partitioned below. A selector means an
exact set of rows in this checked-in manifest, not permission to hide every future name in
that package. Prefixes include the final dot, so sibling package names cannot match.
Each selected row owns its `symbol` only. Class methods count separately; update all affected
declarations together when hiding a class. Never remove a `keep` row just to make the guard
pass. A class rename that would affect a kept member must be split or reviewed first.

For every item, update its production callers and existing tests in the same change;
remove the corresponding debt rows from the YAML and census only once those public names
are actually gone. Keep a real seam's signature unchanged. A new public interface must
delete at least two existing public interfaces **in the same proposed change**, or it is
refused; earlier cleanup does not create credits for later additions. Private names and
private helpers do not create a replacement public API. Do not retain public compatibility
aliases after claiming a name has been retired.

All acceptance commands run at the repository root with the server environment selected:

```bash
export PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -m pytest -q tests/server/test_interface_freeze.py
PYTHON="$PYTHON" scripts/gate.sh
```

Call these two commands **G** below. Each item must pass its focused command **and G**
before the next item starts. Existing tests establish CPU/import/contract behavior, not
native GPU correctness, transport across hosts or device performance. Keep the tests'
current numerical expectations; do not weaken them to accommodate a rename.

LOC estimates mean physical lines added plus removed across production code, caller/test
updates and manifest/census retirement, with an edited line counted twice. They are planning
estimates, not measured savings. No feature implementation, device backend or GPU validation
is included. Recount after the integrator checks the task scope against its actual source.

| Order | Owned debt selector | Work and classification | Estimated changed LOC | Focused acceptance, then G |
| --- | --- | --- | ---: | --- |
| 1 | `verdict == delete` | Remove the four caller-free declarations listed below. **Mechanical.** | 50 | `"$PYTHON" -m pytest -q tests/server/adapter tests/server/test_dry_run.py tests/server/lab` |
| 2 | `verdict == hide` and symbol prefix `superinfer.server.` or `superinfer.observability.` | Privatize Surface construction/formatting details and the observation implementation. **Mechanical**, except a rename crossing a kept signature is stopped for review. | 900 | `"$PYTHON" -m pytest -q tests/server/http tests/server/observability tests/server/test_cli.py tests/server/test_dry_run.py tests/server/test_contract.py tests/server/test_info_routes.py` |
| 3 | `verdict == hide` and symbol prefix `superinfer.engine.`, `superinfer.router.`, `superinfer.balance.`, `superinfer.cache.` or `superinfer.disagg.` | Privatize concrete scheduling, transport and engine helpers behind their existing protocols. **Mechanical**, with subprocess/pickle checks required. | 1,400 | `"$PYTHON" -m pytest -q tests/server/adapter tests/server/router tests/server/balance tests/server/cache tests/server/disagg tests/server/kernels/test_mpk.py tests/server/test_engine_seam.py` |
| 4 | `verdict == hide` and symbol prefix `superinfer.managers.` or `superinfer.models.`, excluding `superinfer.models.ports.` | Privatize concrete encoders/parsers, marker constants and registry implementation details while retaining the text contracts. **Mechanical.** | 650 | `"$PYTHON" -m pytest -q tests/server/text tests/server/models/test_registry.py tests/server/http` |
| 5 | `verdict == hide` and symbol prefix `superinfer.models.ports.` | Privatize port implementation/planning helpers without changing the worker boundary or enabling unsupported families. **Mechanical.** | 400 | `"$PYTHON" -m pytest -q tests/server/models tests/server/test_dry_run.py tests/server/test_probe_gate.py tests/server/test_engine_seam.py` |
| 6 | `verdict == hide` and symbol prefix `superinfer.kernels.` | Privatize probe/render/indexer implementation details; preserve existing diagnostic and kernel entry points. **Mechanical.** | 400 | `"$PYTHON" -m pytest -q tests/server/kernels tests/server/test_probe_gate.py tests/server/ortho` and `"$PYTHON" -m superinfer.kernels.render --check` |
| 7 | `verdict == hide` and symbol prefix `superinfer.bench.` or `lab.` | Privatize measurement fixtures, parser builders, backend classes and local formatting/calculation details. **Mechanical**, preserving experiment artifacts and CLI behavior. | 1,700 | `"$PYTHON" -m pytest -q tests/server/bench tests/server/lab` |
| 8 | `verdict == merge` | Replace the three duplicate H200 selector interfaces below with existing kernel-option data and private availability checking. **Judgement: architecture review required.** | 350 | `"$PYTHON" -m pytest -q tests/server/models/test_h200_profiles.py tests/server/models/test_worker.py tests/server/ortho tests/server/kernels/test_ranking.py tests/server/test_dry_run.py` and `"$PYTHON" -m superinfer.kernels.render --check` |
| 9 | No current debt row; reviewed amendment of the kept wire/text boundary | Correct the Surface back-dependencies and engine-name branch described below. **Judgement; a separate approved freeze amendment is required before dispatch.** | 650 | `"$PYTHON" -m pytest -q tests/server/text tests/server/http tests/server/test_engine_seam.py tests/server/test_info_routes.py tests/server/test_contract.py` and `"$PYTHON" -m pytest -q tests/server/test_engine_seam.py::test_request_path_does_not_import_surface` (new assertion in that item), then G |

**Estimated total: 6,500 changed LOC**: 5,850 for items 1–8 and a separate conditional
650-LOC allowance for item 9. The measured document-retirement floor for items 1–8 is
2,539 lines (respectively 28, 368, 662, 246, 85, 150, 978 and 22), counted from each
current YAML declaration's physical lines plus its census row. The remaining estimate
allows for source/caller/test edits and updates to affected class signatures.
Items are ordered for one owner per path, not for parallel
integration. Item 8 follows the port/probe renames; item 9 follows review of the resulting
smaller surface. No estimate constitutes permission to change a kept signature.

## Concrete removals, callers and affected files

**1 — Remove four dead declarations.** Own exactly
`superinfer.engine.ipc.WorkerCommand`, `superinfer.engine.ipc.WorkerEvent`,
`superinfer.server.dryrun.PLATFORMS`, and `lab.backends.HBM_BYTES_PER_GPU`.
Each occurs only at its declaration in executable source; they are unused union aliases
or constants, not the IPC message classes or a working memory-capacity computation.
Files: `superinfer/engine/ipc.py`, `superinfer/server/dryrun.py`, `lab/backends.py`,
the YAML/census and this item's integration report. There are no existing caller edits.
Re-run `rg -n '\b(WorkerCommand|WorkerEvent|PLATFORMS|HBM_BYTES_PER_GPU)\b' superinfer lab deepinfer scripts tests`
before removing them; after removal, it must have no executable-source hits. A new caller
invalidates the deletion verdict and requires re-evaluation, not deletion of that caller.

**2 — Surface and observation privacy.** Files: `superinfer/server/{app,args,dryrun,launch,__main__,protocol}.py`
as required by the selected rows, `superinfer/observability/__init__.py`, observation imports
in `superinfer/engine/{deepinfer_adapter,mpk,stub}.py`, `superinfer/router/engine.py`, and
the focused tests above. Examples of real implementation details are the formatter used by
`configure_logging`, the request observation/context machinery used by `app.py`, and CLI
parser construction used by `server.__main__` and `dryrun.main`. They have callers and must
be hidden, not called dead code. Preserve emitted record keys, bounded logging, request-ID
propagation, cancellation and exactly one terminal record. Observation is a Request path
decoration; do not turn it into another public protocol or route. `route_table` is also
used by `scripts/gate.sh`; if its row is retired, update that script atomically.

**3 — Engine-side implementation privacy.** Files: the selected source modules under
`superinfer/{engine,router,balance,cache,disagg}/`, composition imports in
`superinfer/server/launch.py`, and the corresponding adapter/router/balance/cache/disagg
test files. Concrete examples are `deepinfer_adapter.to_sampling_params`, `to_token_delta`
and `to_finish_reason`: their production calls are within that same adapter's worker/conversion
path; `tests/server/adapter/test_conversions.py` tests the boundary values directly. Preserve
those tests after renaming. Worker entry points and IPC dataclasses may be referenced by
spawn or pickle name, so migrate process targets, fake workers and imports together; do not
rename only the declaration. Do not merge `deepinfer_adapter.load_tokenizer` into
`models.tokenizer.load_hf_tokenizer`: the former deliberately preserves native tokenizer
BOS/PAD/multimodal fixups. Keep the current explicit PD/prefix refusals and memory ownership.

**4 — Text implementation privacy.** Files: `superinfer/models/{chat,parsers,registry,tokenizer}.py`,
`superinfer/managers/{detokenizer,tokenizer_manager}.py`, `superinfer/server/launch.py`,
`tests/server/text/` and `tests/server/models/test_registry.py`. `TokenizerManager` selects
encoder/parser implementations through `CHAT_ENCODERS`, `REASONING_PARSERS` and
`TOOL_PARSERS`; the concrete family classes are not separate serving seams. Keep family
keys and golden prompts unchanged. The DeepSeek and GLM reasoning parsers share a base but
have distinct exit markers, while Kimi adds undecided-channel handling: do not merge these
implementations just because two subclasses are short. This item does not remove their
behavior and does not resolve the wire-type dependency addressed in item 9.

**5 — Port implementation privacy.** Files: `superinfer/models/ports/{plan,runtime,worker,glm53,kimi_k3,h200}.py`,
their selected callers in `superinfer/server/dryrun.py`, `superinfer/kernels/probe.py`,
`scripts/probe_gate.py`, and `tests/server/models/`. Helpers such as layer-schedule validation
have real GLM/Kimi plan callers. Preserve complete/disjoint schedule validation, source
checkpoint dimensions and the worker-local registration rule. `PortRuntime` is an unimplemented
device boundary in this checkout, not evidence that its operations are dead: no missing
implementation becomes a deletion candidate merely because production launch refuses it.

**6 — Kernel and diagnostic privacy.** Files: `superinfer/kernels/{table,probe,render}.py`,
`superinfer/kernels/indexer/{reference,triton_mqa,paged_decode}.py`, direct imports in the
benchmark/lab code where selected, `tests/server/kernels/`, and relevant script callers.
Tiling/alignment constants and source-extraction paths belong to the implementation. Keep
optional-device function definitions discoverable by the freeze guard, even when the local
environment cannot import Triton. Preserve no-device status and the distinction between
table selection, import availability and executed numerical correctness. A CPU test skip
is not new evidence for an indexer on a GPU.

**7 — Experiment privacy.** Files: `superinfer/bench/{__main__,kernels,serve,shapes}.py`,
`lab/{config,backends,run,rules,compare,report,estimate}.py`, references in `lab/configs/*.yaml`
when prose names change, and `tests/server/{bench,lab}/`. The lab lives at top-level `lab/`,
not `superinfer/lab/`. `lab.backends.KernelBackend` calls benchmark shape/timing helpers and
subclasses its timing context; these are real Experiment-internal dependencies. Migrate
them together instead of deleting them as test-only. Preserve configuration hashes, JSONL
fields, run names, synthetic labels, dirty-tree policy, pairing rules and refusal exit
codes. Keep all production imports pointed away from `lab`; do not solve a helper import
by moving experimental policy into the serving path.

**8 — One kernel-selection representation.** Own exactly
`superinfer.models.ports.h200.KernelChoice`,
`superinfer.models.ports.h200.KernelChoice.select` and
`superinfer.models.ports.h200.H200Profile.select`.
Files: `superinfer/models/ports/h200.py`, port/dry-run/probe consumers of its return values,
`tests/server/models/test_h200_profiles.py`, `tests/server/models/test_worker.py`, and any
changed freeze declarations. `profile_for` currently turns `KernelSet.options` into a
second representation retaining only the first two options. Both `select` methods are
exercised by profile tests; no current serving caller invokes them. This is duplicate
selection machinery, not proof that availability checking is unnecessary.

Use the existing ordered `KernelOption`/`KernelSet` data as the canonical representation;
keep any check against the actually built implementations private at the port/backend
boundary. Preserve first-available ordering, rejection when no option is built, GLM EP
restrictions and the prohibition on invented Kimi/SM90 fallbacks. Do not change
`KernelSet.select` to mean "whatever is installed": static table resolution and built
availability remain different operations. If replacing `H200Profile.kernels` changes a
kept field contract, that exact signature change needs an accompanying reviewed freeze
amendment; the three merge verdicts do not authorize unrelated native API changes.

**9 — Wire adaptation remains a reviewed design item.** Current owned inspection anchors:
`superinfer.managers.tokenizer_manager.TokenizerManager.prepare_chat`,
`TokenizerManager.prepare_completion`, `superinfer.models.chat.ChatEncoder.encode`,
the concrete encoders' `encode` implementations, and
`superinfer.server.app.create_app`'s `/server_info` handler. Files: `superinfer/server/{app,protocol}.py`,
`superinfer/managers/tokenizer_manager.py`, `superinfer/models/chat.py`, text/HTTP/import-boundary
tests, and the reviewed YAML/census amendments. Today the manager and chat encoder import
`server.protocol`, and the route chooses a PD explanation by `info.engine == "deepinfer"`.
Those are real exceptions to the target six-noun ownership direction.

The review must choose how to move wire-model unpacking to Surface while keeping neutral
`PreparedRequest`/`EngineRequest` values downstream, and where existing engine capability
data can supply the explanation. Existing manager/encoder signatures are currently **keep**;
renaming annotations or accepting arbitrary dictionaries would change a real contract.
Before dispatch, identify the exact two interfaces retired for each replacement, state the
replacement signature and semantics, and add the dependency-direction assertion that fails
on today's imports. If that exchange cannot be made without losing behavior, defer it and
record the exception. Do not add request fields, routes or an extra Engine method to close
this architecture item.

## Coverage and closeout

Items 1 and 8 exhaust `delete` and `merge`; items 2–7 partition `hide` by package.
The checked-in snapshot assigns 351 debt rows exactly once: item counts are
4, 51, 93, 31, 12, 21, 136 and 3. The exposed native contracts remain in `keep`;
this queue does not authorize edits to native engine interfaces.
The integrator must compare the selected symbol union with the manifest debt keys before
dispatch and after every retirement: zero overlap and zero unowned debt rows are required.
Any native-exposure or root-package debt outside these selectors requires an explicit item
before dispatch, not silent inclusion in a broad rename. Item 9 is intentionally outside
that debt partition because its inspected signatures remain in the keep set.

The integrator records each item's actual changed LOC, retired symbol names and focused/G
results. Preserve the negative freeze checks: an added public symbol, signature mutation and
deleted declared symbol must still fail after the migration. No step in this queue adds a
runtime feature or changes the eight-route HTTP contract.
