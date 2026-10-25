# CX-CAND: candidate indexer capability resolution

Branch: `cx-cand`, starting at `e37b28f`. Brief: `docs/brief-cx-cand.md`.

The device probe now resolves `candidate_index` to `triton_candidate_mqa_logits` when
`triton_indexer` is detected. Torch remains the last option and is selected when the build
capability is absent. Both candidate and decode use the existing `triton_indexer` capability.

## Diagnosis, reported before edits

**One-line cause:** at starting commit `e37b28f`, `superinfer/models/ports/h200.py:173`
called `build_profile(platform, table=table).kernels` without detected build capabilities,
so the probe discarded the Triton candidate option even when the running process provided it.

The table was already correct: `deepinfer/kernels.toml:151-157` puts the Triton option before
torch, with `requires = ["triton_indexer"]` at line 154. `deepinfer/platform.py:341-343`
records and drops options missing required capabilities. Runtime `PlatformGPU` already calls
`detect_capabilities`; the probe's `kernel_sets` bridge did not. No table reorder or capability
rename was needed. The existing DeepGEMM SM90 MQA entry is dense; the candidate-only sparse
entry is restricted to SM100 at the pinned source, as recorded in the table and
`docs/reports/index-idxc.md`.

Before any edits, the resolver printed:

```text
architecture-only capabilities= ['cuda_runtime']
candidate_index options= ['torch_candidate_mqa_logits']
reason= sm90: family 'deepseek_v4_1' role 'candidate_index' selects 'torch_candidate_mqa_logits'; skipped 'triton_candidate_mqa_logits' (lacks triton_indexer)
triton_indexer-satisfied capabilities= ['cuda_runtime', 'triton_indexer']
candidate_index options= ['triton_candidate_mqa_logits', 'torch_candidate_mqa_logits']
reason= sm90: family 'deepseek_v4_1' role 'candidate_index' selects 'triton_candidate_mqa_logits'
```

After creating the CUDA environment, the same discrepancy was reproduced with real installed
Triton exports, before changing production code: `detect_capabilities(platform_facts("sm90"))`
returned `['cuda_runtime', 'triton_indexer']`, but `probe_roles(("sm90",), statuses={})`
still selected `torch_candidate_mqa_logits` with `last_resort_torch=true` and no alternatives.

## Implementation diff

The device probe requests capability detection explicitly. A no-device probe remains static,
does not import optional kernel packages, and reports `usable=null`.

```diff
 # superinfer/kernels/probe.py
-    for family, platform, kernels, every_platform in kernel_sets(platforms, table_path):
+    for family, platform, kernels, every_platform in kernel_sets(platforms, table_path, detect_build_capabilities=statuses is not None):

 # superinfer/models/ports/h200.py
-from dataclasses import dataclass
+from dataclasses import dataclass, replace
-def kernel_sets(platforms=None, table_path=None):
+def kernel_sets(platforms=None, table_path=None, *, detect_build_capabilities: bool = False):
-    from deepinfer.platform import NATIVE_FAMILY, build_profile, load_kernel_table, platform_facts, resolve_kernels
+    from deepinfer.platform import NATIVE_FAMILY, build_profile, detect_capabilities, load_kernel_table, platform_facts, resolve_kernels
     table = load_kernel_table(table_path)
     for platform in table.platforms if platforms is None else platforms:
+        facts = platform_facts(platform, table)
+        if detect_build_capabilities:
+            facts = replace(facts, capabilities=detect_capabilities(facts))
         # For each family supported by the platform:
-                kernels = build_profile(platform, table=table).kernels
+                kernels = build_profile(platform, table=table, capabilities=facts.capabilities).kernels
-                kernels = resolve_kernels(platform_facts(platform, table), family, None, table)
+                kernels = resolve_kernels(facts, family, None, table)
```

Detection runs once per platform; native and port families receive the same capabilities.
It stays inside the existing allowed resolver bridge. No frozen seam, `deepinfer/` file,
vendor source, or submodule pin changed; no change request was needed.

The initial full gate also exposed five pre-existing toxicity-report failures. At `HEAD`,
`bench/tox/model.py` searched for calls that earlier indexer changes had renamed. Three anchor
strings were repaired so the existing strict source checks and report generation work:

```diff
-_v4("index_attn.py", "return deep_gemm.fp8_fp4_paged_mqa_logits(")
+_v4("index_attn.py", "dense = deep_gemm.fp8_fp4_paged_mqa_logits(")
 # Both torch decode report rows, scoped to _compute_decode_p_sum:
-_v4("index_attn.py", "return torch_candidate_mqa_logits(", "def _compute_decode_p_sum(")
+_v4("index_attn.py", "return paged_logits(", "def _compute_decode_p_sum(")
```

The torch branch binds `paged_logits = torch_candidate_mqa_logits` before that call.
This repairs source locations; benchmark assumptions, estimates, and assertions are unchanged.
`tests/server/bench/test_toxicity.py`: **19 passed, 1 skipped**, exit 0.

## Regression proof

Added six cases in `tests/server/kernels/test_candidate_resolution.py`. They check device-probe
parity with the runtime resolver using the shipped table, absent and partially built indexer
packages, both exports present, candidate/decode ordering (including page-128 decode), static
probing without capability detection, and the SM90 CLI JSON line.

Before the production fix:

```text
.venv/bin/pytest -q tests/server/kernels/test_candidate_resolution.py
FAILED test_device_probe_matches_runtime_capabilities[both-kernels]
FAILED test_sm90_probe_cli_reports_available_candidate_kernel
2 failed, 4 passed, 1 warning in 0.06s
exit 1
```

Both failures observed torch while expecting Triton. The pre-existing direct table test already
passed; these new failures isolate the actual probe-to-resolver defect without altering the table.

After the fix:

```text
.venv/bin/pytest -q tests/server/kernels/test_candidate_resolution.py
6 passed, 1 warning in 0.04s
exit 0

.venv/bin/pytest -q tests/server/kernels/test_candidate_resolution.py \
  tests/server/kernels/test_probe.py tests/server/kernels/test_indexer_triton.py \
  tests/server/test_engine_seam.py tests/server/test_contract.py
47 passed, 4 skipped, 1 warning in 1.01s
exit 0
```

The original candidate/probe files had 17 passing and 4 skipped cases before this change;
the new file adds six CPU cases. The four device cases skip in the CPU environment.
The warning is Starlette's existing deprecated AnyIO `BlockingPortal` alias.

## New probe line

Command, run in the CUDA environment with actual installed package detection:

```sh
.venv/gpu/bin/python - <<'PY'
import json
from dataclasses import asdict
from superinfer.kernels.probe import probe_roles
from superinfer.models.ports.h200 import kernel_sets
for family, _, kernels, _ in kernel_sets(("sm90",), detect_build_capabilities=True):
    if family == "deepseek_v4_1":
        print([o.kernel for o in kernels.options("candidate_index")])
        print(kernels.reason("candidate_index"))
for row in probe_roles(("sm90",), statuses={}):
    if row.model_family == "deepseek_v4_1" and row.role == "candidate_index":
        print(json.dumps(asdict(row)))
PY
```

Output (exit 0):

```text
['triton_candidate_mqa_logits', 'torch_candidate_mqa_logits']
sm90: family 'deepseek_v4_1' role 'candidate_index' selects 'triton_candidate_mqa_logits'
{"model_family": "deepseek_v4_1", "role": "candidate_index", "platform": "sm90", "facts": {}, "kernel": "triton_candidate_mqa_logits", "last_resort_torch": false, "alternatives": ["triton_candidate_mqa_logits"], "usable": true, "detail": "in-tree implementation"}
```

This is SM90 **profile resolution with locally detected build capabilities**, not execution on
SM90. `statuses={}` exercises the device-mode resolver; it supplies no vendor-kernel availability
claims. The CLI's real-device mapping intentionally has no SM89 serving profile. A separate CPU
CLI run produced 58 `no_device` kernel rows and kept the static candidate fallback with
`usable=null`. The new CLI regression simulates SM90 to check its JSON output end to end.

## Numerical validation on local SM89

Device: NVIDIA GeForce RTX 4070 Ti SUPER, compute capability `(8, 9)`, 16 GiB;
driver `615.71.09`. Python `3.12.13`, torch `2.10.0+cu128`, Triton `3.6.0`.

```text
.venv/gpu/bin/python -m pytest -q -s tests/server/kernels/test_indexer_triton.py -k matches_reference
4 passed, 2 deselected, 1 warning in 2.07s
exit 0
```

Metric: `max(abs(kernel - fp32_reference)) / max(abs(fp32_reference))` over valid columns,
with tolerance `1e-5`. Every case also passed exact `-inf` mask placement and output shape/stride.

| Case | Queries × heads × candidate columns | Q / layout | Measured error |
|---|---|---|---:|
| small | 3 × 16 × 16 | FP8 / gathered, unaligned starts | 3.519e-7 |
| model-heads | 64 × 32 × 2048 | FP8 / gathered | 2.068e-7 |
| model-heads-64-bf16q | 16 × 64 × 1024 | BF16 / gathered | 1.552e-7 |
| long-context-paged | 4 × 32 × 16384 | FP8 / paged, page size 64 | 2.972e-7 |

These are fresh device measurements of the default kernel against the independent fp32 reference,
not prior report numbers or compile-only results. No H200 correctness or performance claim is made.

## Full gates and environment

Three final sequential runs of the exact command `scripts/gate.sh` use the local CPU `.venv`.
Each imported 54 modules and checked all 8 routes before running the full server test suite:

| Run | Exit | Output tail |
|---|---:|---|
| 1 | 0 | 1081 passed, 142 skipped, 1 warning in 37.23s |
| 2 | 0 | 1081 passed, 142 skipped, 1 warning in 37.15s |
| 3 | 0 | 1081 passed, 142 skipped, 1 warning in 37.49s |

The diagnostic full run before the fix, including the newly added regression tests, had
7 failures: the two expected new regressions and five stale toxicity-anchor failures.
The final gates include all those tests with their assertions intact.

Environment setup (worktree-local; cached package installs):

```sh
uv venv .venv --python 3.12
uv pip install --offline --python .venv/bin/python -r requirements-server.txt
uv venv .venv/gpu --python 3.12
uv pip install --offline --python .venv/gpu/bin/python \
  --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ torch==2.10.0+cu128
uv pip install --offline --python .venv/gpu/bin/python -r requirements-server.txt
```

Ruff `0.17.2` was installed separately into `.venv` for checks. The new test file passes Ruff
lint and formatting; the edited production function ranges pass formatting. Full-file lint on
the two probe/resolver files reports the same 11 pre-existing annotation/zip diagnostics before
and after, with no new findings. `git diff --check` passes. Local raw logs are under
`.venv/cx-cand-*.log`; the evidence needed for review is included above.

## Changed files and waiting on

| File | Added / removed lines |
|---|---:|
| `superinfer/models/ports/h200.py` | +10 / -5 |
| `superinfer/kernels/probe.py` | +5 / -2 |
| `bench/tox/model.py` | +3 / -3 |
| `tests/server/kernels/test_candidate_resolution.py` | +102 / -0 |
| `docs/reports/cx-cand.md` | +227 / -0 |

No CX-CAND task waits on another group. Actual SM90/H200 execution remains unverified on this
SM89 machine. No push or merge was performed.
