# Group E — model families

Worktree `/home/ckl/projects/superinfer-wt/E`, branch `E`, baseline `a96d390` (worker briefs
on top of freeze `61bfbc7`). Code commits: `07c8c3b`, `52eb456`. No push or merge.

## Tasks

* **T-E1 complete:** `resolve_family` matches only the first architecture, with offline config
  excerpts for all three families and supported-architecture errors for malformed/unknown input.
  Both new architecture/model-type pairs cite the owner's verified config.json decision D-4.
  Recurrent families reserve one final prompt token for logits; they need exact state snapshots,
  not SWA replay. Snapshot cadence remains D-3, independent of that margin. GLM image support
  stays conservatively disabled for this text port. DeepSeek's context/parameter counts remain
  `None`: the supplied V4.1 primary-source inventory does not give those values. No V3/V4
  parameter counts were substituted. There are no `TODO(research)` or group-E tagged raises
  left in the owned Python code.
* **T-E2 CPU portion implemented; GPU port incomplete:** GLM plans contain exactly 45 target
  layers, 34 KDA and 11 NoPE sparse MLA; the first 3 MLPs are dense. The separate 1-layer MTP
  head is recorded, not added to target execution. Geometry, indexer, routing, FP8/128-block
  expert format, mHC 4-stream/20-iteration parameters and SM90 choices follow the research and
  kernel matrix. Worker dispatch and registration are tested. Concrete GPU runtime, 2-layer
  HF-logits validation and full-model HTTP greedy smoke are still outstanding.
* **T-E3 CPU portion implemented; GPU port incomplete:** Kimi plans contain exactly 93 target
  layers, 69 KDA and 24 gated NoPE MLA, with one dense MLP in layer 0. This is not 94 attention
  layers. The one-based HF schedule becomes zero-based indices; the final two MLA layers are
  consecutive. Plans carry AttnRes block size 12 / 8 blocks, latent MoE 7168→3584, SiTU-GLU,
  896/top-16/2-shared experts, routed-only MXFP4 storage and 576-wide MLA cache geometry.
  The H200 profile selects Marlin W4A16 dequant-to-BF16 compute, portable AttnRes/latent-MoE,
  BF16 KV, 32K context and 16 GPUs, with prefix reuse disabled. GPU runtime, numerical and
  two-node serving validation remain outstanding.

Both new `engine_architecture` fields deliberately remain `None`, as the plan requires until
the ports run. The CPU executor dispatches operations to a required worker-owned runtime; it
does not implement the numerical kernels, checkpoint loader or cache allocator itself. There
is no default runtime, fake GPU execution, GPU parity claim or enabled serving path. H200 tests
for numerical parity and full serving still need to be implemented with that concrete runtime;
this round adds CPU tests only, so `-m gpu tests/server/models` is not an acceptance result.

## Tests and acceptance

Before: **75** tests under `tests/server`, **0** under `tests/server/models`.
After: **136** under `tests/server`, **60** under `tests/server/models`.
Added: registry **14**, GLM **5**, Kimi **6**, partition/immutability **20**, H200 profile data
**6**, import-boundary regression **7**, worker registration **2**, plus **1** top-level seam
test that HTTP imports never load worker ports. Scalar worker runtimes trace dispatch and
ownership only; they are not numerical model references.

Created a Python **3.12.13** `.venv` using `uv venv --python 3.12 .venv` and installed
`requirements-server.txt`. Added a local, untracked `.venv` site-packages
`superinfer-worktree.pth` containing the worktree root so the standalone pytest executable can
import this checkout without invoking the CUDA-dependent project build. Torch is not installed.

Actual acceptance command, **exit 0**:

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/models
```

Output tail (the repeated pre-existing Starlette deprecation warning is omitted):

```text
== import check
imported 40 modules
== route table
8 routes
== pytest
136 passed, 1 warning in 1.43s
............................................................             [100%]
60 passed, 1 warning in 0.21s
```

`git diff --check` passed. `git diff --name-only a96d390 -- deepinfer` is empty.
No GPU checkpoint or kernel test was run. Direct Hugging Face config fetches timed out;
hf-mirror returned 403. The checked-in fixtures are explicitly documented reduced excerpts
from the research/owner decisions, not claimed fresh downloads or complete loader schemas.

## Change requests and the skeleton defect caught

`docs/CHANGE-REQUESTS.md` contains the owner-approved **D-2** allowlist change, implemented
with the matching internal-API documentation in `52eb456`. Imports stay lazy; runtime
registration requires a spawned process and preserves existing DeepInfer registry entries.
The other entry records **pending C/G runtime integration**: DeepInfer's current config loader
accepts only `deepseek_v41` and builds its specific metadata/cache layout. In-memory model
registration alone does not remove that restriction. No frozen Engine field/signature changed.

Our port import test caught a real skeleton defect: the module-level import guard called
`ast.walk` on top-level function definitions, so it rejected imports inside worker functions
despite explicitly allowing them. Corrected traversal skips function bodies but still checks
module, conditional and class bodies. Six regression cases cover the distinction. The
server-import subprocess tests continue to assert no GPU libraries and now no worker ports.

## Waiting on

* **D-3:** recurrent checkpoint cadence and safe retention/reuse; neither profile enables reuse.
* **D-12:** Kimi's two-node, 16-H200 launch and capacity validation, plus C/F multi-node runtime.
* **D-15:** BF16 vs FP8 KV accuracy/memory decision; profiles use the documented BF16 default.
* **D-6, D-16:** remain open per the common brief. They did not block CPU plans; failover and
  text-encoding integration remain outside E's ownership.
* **C/G and H200 access:** real per-family checkpoint/metadata/cache runtimes, built kernels,
  and the T-C3/T-F4 prerequisites for full-model acceptance. A runtime factory, not just access
  to a GPU, is still required engineering work. D-14 pins stay unchanged; D-18's Kimi path is
  documented dequant-to-BF16 Marlin, not native SM90 FP4.

## Exact actionable TODO(h200) list

These are the five actionable source markers, verbatim. Other occurrences of the marker in
module/README prose describe the convention and are not additional tasks.

1. `superinfer/models/registry.py:78` (GLM engine architecture):
   `TODO(h200): enable after the worker port passes HF logits + serving checks.`
2. `superinfer/models/registry.py:98` (Kimi engine architecture):
   `TODO(h200): enable after the worker port passes HF logits + serving checks.`
3. `superinfer/models/registry.py:106` (Kimi prefix reuse):
   `TODO(h200): validate reuse before enabling it; the H200 recipe disables it (§3).`
4. `superinfer/models/ports/worker.py:8`:
   `TODO(h200): implement and validate the checkpoint/quantization/cache runtime factory with C/G.`
5. `superinfer/models/ports/worker.py:9`:
   `TODO(h200): validate SM90 kernels, recurrent-state lifecycle, HF logits and full-model serving.`

Items 4–5 include exact weight-name/shape coverage; FP8 block scales and MXFP4 E8M0 dequant;
actual mHC/AttnRes/SiTU and latent-MoE numerical operations; KDA conv/recurrent state allocation,
fork/abort/checkpoint lifetimes; NoPE 512/576 cache compatibility with the installed kernels;
BF16 KV accuracy/capacity; concrete GPU numerical/HTTP test harnesses; 2-layer (KDA + MLA)
HF-logit comparisons; GLM 8-H200 and Kimi 16-H200 greedy HTTP smoke tests. Only after those
checks may the registry advertise the class names already used by the worker port modules.

## Files changed

Line counts below are additions/deletions versus `a96d390`, including both implementation
commits and this report. No files under `deepinfer/`, `csrc/` or `vendor/` changed.

| File | + | − |
|---|---:|---:|
| docs/CHANGE-REQUESTS.md | 19 | 0 |
| docs/internal-api.md | 8 | 2 |
| docs/reports/group-E.md | 159 | 0 |
| superinfer/models/registry.py | 28 | 14 |
| superinfer/models/ports/README.md | 35 | 0 |
| superinfer/models/ports/__init__.py | 6 | 0 |
| superinfer/models/ports/glm53.py | 56 | 0 |
| superinfer/models/ports/h200.py | 80 | 0 |
| superinfer/models/ports/kimi_k3.py | 56 | 0 |
| superinfer/models/ports/plan.py | 159 | 0 |
| superinfer/models/ports/runtime.py | 51 | 0 |
| superinfer/models/ports/worker.py | 97 | 0 |
| tests/server/models/__init__.py | 1 | 0 |
| tests/server/models/fixtures/README.md | 18 | 0 |
| tests/server/models/fixtures/deepseek_v4_1/config.json | 6 | 0 |
| tests/server/models/fixtures/glm_5_3/config.json | 153 | 0 |
| tests/server/models/fixtures/kimi_k3/config.json | 163 | 0 |
| tests/server/models/helpers.py | 61 | 0 |
| tests/server/models/test_glm53.py | 69 | 0 |
| tests/server/models/test_h200_profiles.py | 53 | 0 |
| tests/server/models/test_import_boundary.py | 28 | 0 |
| tests/server/models/test_kimi_k3.py | 70 | 0 |
| tests/server/models/test_plans.py | 55 | 0 |
| tests/server/models/test_registry.py | 45 | 0 |
| tests/server/models/test_worker.py | 104 | 0 |
| tests/server/test_engine_seam.py | 22 | 9 |
