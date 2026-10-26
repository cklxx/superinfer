# CX3 tasks 02/03: packed CPU Engram implementation and acceptance

[The diagnosis](engram-cpu-diagnosis.md) was written before implementation and
records the starting shapes, bytes and refusal. All four BF16 module operations
already existed. This change closes the release-storage gap in that module:

- `build_engram_plan(..., weights="w4a8")` and the gather subplan now declare the
  release's packed weights and exact stored parameter bytes. Hash windows and
  hash IDs are counted as int32, rather than BF16.
- The normal `ParameterMap`, safetensors loader and fusion preserve the FP8
  table's **row/32-column** scales and the projection's **32x32 block** scales.
  Only the two named Engram operands gain permission to remain packed; norms
  and other unsupported operands retain their existing refusals.
- The CPU adapter selects table codes and scales for the requested local rows,
  widens those rows to BF16, and projects with the existing tiled packed-linear
  implementation. The existing host hash and gate consume/produce real tensors
  through the normal port binding and op dispatch.

The new tests write actual safetensors FP8/UE8M0/BF16 payloads and load them through
`bind_runtime(..., device="cpu")`. Expected rows and projection operands are
independently widened using torch exponent arithmetic; the gate is checked
exactly at BF16 against NumPy float64 normalization. The fixture includes distinct
scale exponents across rows and column groups, a projection spanning two operand
tiles, colliding windows, duplicate rows, image masking, a nonzero local block
origin and remote-row refusals. Wrong scale geometry and each missing op are
refused. The selection tests now import `WiringError` and `require_engram_support`
from the port. The device wrapper uses that same structural guard and supplies
its unchanged SM90/NVSHMEM capability gaps. Assertions, test markers and the
device-refusal tests are unchanged by this repair. The new tests use no
substituted runtime or patched dependency.

The first four tests were run before implementation:

```text
$ python -m pytest -q tests/mpk/test_engram_packed_cpu.py
4 failed in 0.92s
```

The failures were the missing packed-builder API (three tests) and incorrect
integer operand byte accounting (one test). The final file contains ten cases.

Task 03 rebased the branch onto lead3 `b729a5b`, retaining lead3's excluded-table
accounting and adding the explicit consumer/table validation from this branch.
The earlier preflight and subset implementations were already integrated on
lead3, so their duplicate commits were omitted during the rebase.

The two original script failures reproduced as a missing interpreter:

```text
timeout: failed to run command '/home/ckl/projects/superinfer-wt/CX3/.venv/bin/python': No such file or directory
```

On the original `6e0b568` tree with the packed changes applied, setting the
scripts' documented `PY` override made both original script tests pass unchanged:
`2 passed in 24.29s`. Neither script had passed the device refusal. This worktree
now has an ignored `.venv` symlink to the installed environment, so the scripts'
default interpreter and the pytest interpreter agree without a `PY` override.

The packed change does allow the **standalone CPU module** to load and execute
release-format operands. It does not authorize the release decoder or any device
Engram task. Separately, lead3's `20aa2d4` makes its generated smoke fixture
declare no Engram; that fixture passes, while explicit Engram smoke fixtures and
the eight-card release audit still end in their recorded REFUSED verdicts.

Commands below use the installed venv, hide CUDA and limit CPU library threads:

```sh
export PATH=/home/ckl/projects/superinfer/.venv/bin:$PATH
export PY=/home/ckl/projects/superinfer/.venv/bin/python
export TMPDIR=/data/tmp CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Final task 03 suite results are recorded below after the lead3 rebase. The
following task 02 results are retained as earlier, narrower evidence.

The first rebased MPK run found four environment failures in lead3's newly
added `test_tma_native_plan.py`: the native libraries/core were not installed
in CX3 (`4 failed, 348 passed, 77 skipped`). All four failed at import, naming
the missing `libabstract_subexpr.so`. The existing lead3 artifacts and headers
were copied into their ignored runtime locations after verifying that all seven
native patches match this worktree byte for byte. The copied binary hashes and
sizes are in `/data/tmp/cx3-engram-03/native-artifacts.json`. With CUDA 12.8's
library directories on `LD_LIBRARY_PATH`, the actual native task-graph tests
passed unchanged: `4 passed in 4.92s`. No source or test was changed to repair
this environment, and no device execution was used.

```text
$ python -m pytest -q -m portable
140 passed, 305 deselected, 2 warnings in 93.28s (0:01:33)
$ python -m pytest -q tests/mpk/test_engram_packed_cpu.py tests/mpk/test_engram_cpu.py tests/mpk/test_engram_hash.py tests/mpk/test_engram_refusal.py tests/mpk/test_packed.py tests/mpk/test_wire.py tests/mpk/test_cpu_runtime.py tests/mpk/test_cpu_group.py
85 passed in 20.15s
$ python -m pytest -q tests/mpk/test_engram_packed_cpu.py
10 passed in 1.49s
$ python -m ruff check superinfer/mpk/builders/engram.py superinfer/mpk/builders/packed.py superinfer/mpk/builders/packed_weight.py tests/mpk/test_engram_packed_cpu.py
All checks passed!
$ git diff --check
```

Those earlier invocations had no skipped tests. The two portable-suite warnings are the existing
Starlette deprecation and read-only torch buffer warning. The last standalone
and focused runs include the strengthened fixture with two scale column groups
and two projection tiles.

The earlier task 02 adapter-removal check failed at collection:

```text
$ python -m pytest -q tests/mpk/test_port.py::test_the_tree_without_the_mirage_adapter_imports_the_port_and_passes_the_portable_tests
ERROR collecting tests/mpk/test_engram_selection.py
ModuleNotFoundError: No module named 'superinfer.mpk.adapters.mirage'
1 failed in 4.06s
```

Task 03 fixes this import through the shared port guard. The complete adapter
removal check is included in the final MPK suite. The earlier isolated result
below established only the ten new cases in the copied tree:

```text
$ cd /data/tmp/pytest-of-ckl/pytest-229/test_the_tree_without_the_mira0/tree
$ PYTHONPATH="$PWD" python -m pytest -q tests/mpk/test_engram_packed_cpu.py
10 passed in 1.60s
```

The following header-only check allocates no release weights. Numerical execution
was established by the real small payload tests above, not by the header check:

```sh
python - <<'PY'
from superinfer.mpk.adapters.mirage.wire import WiringError, require_engram_support, wire_plan
from superinfer.mpk.builders.engram import build_engram_plan
from superinfer.mpk.builders.weights import map_parameters, release_index
index = release_index()
for layer in index.config['text_config']['engram_layer_ids']:
    plan = build_engram_plan(index.config, layer=layer, weights='w4a8')
    pmap = map_parameters(index, plan)
    require_engram_support(plan, adapter='cpu')
    print(f'CPU layer {layer}: {", ".join(op.name for op in plan.ops)}; mapped={not pmap.unmapped_ops}; parameter_bytes={plan.param_bytes}; resident_header_bytes={pmap.resident_bytes()}')
    print(f'activation_bytes={[op.activation_bytes for op in plan.ops]}')
    try:
        wire_plan(plan, {}, device='cuda:0')
    except WiringError as error:
        print(error)
PY
```

```text
CPU layer 1: engram_hash, engram_gather, engram_projection, engram_gate; mapped=True; parameter_bytes=101535150272; resident_header_bytes=101535150272
activation_bytes=[112, 12384, 63488, 133120]
MPK wiring: Engram refused: no SM90 engram_gather kernel, no SM90 engram_gate task; remote Engram row gathering needs the unimplemented engram_nvshmem_get capability (NVSHMEM across the Engram group with peer-connected GPUs; design target 8xH200)
CPU layer 14: engram_hash, engram_gather, engram_projection, engram_gate; mapped=True; parameter_bytes=101537925968; resident_header_bytes=101537925968
activation_bytes=[112, 12384, 63488, 133120]
MPK wiring: Engram refused: no SM90 engram_gather kernel, no SM90 engram_gate task; remote Engram row gathering needs the unimplemented engram_nvshmem_get capability (NVSHMEM across the Engram group with peer-connected GPUs; design target 8xH200)
```

The default release command still reports the original refusal. The completed
packed module does not authorize the incomplete full decoder:

```text
$ python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json
{"ops": 901, "wired": 901, "unwired": {}, "plan_gaps": {}, "refused": "MPK wiring: Engram refused: no wired n-gram hash producer or row gather; no wired engram_projection or engram_gate consumer; no SM90 engram_gather kernel, no SM90 engram_gate task; remote Engram row gathering needs the unimplemented engram_nvshmem_get capability (NVSHMEM across the Engram group with peer-connected GPUs; design target 8xH200)"}
```

| Piece | CPU proof delivered | Why full release/device acceptance remains unavailable |
| --- | --- | --- |
| `engram_hash` | Literal reference IDs through the CPU dispatcher, with collisions and masked images. | No SM90 is needed to prove the integer maths. The release decoder still lacks the host-input contract for compressed history windows; its current wiring feeds only token IDs. CPU module execution does not establish that persistent-device integration. |
| `engram_gather` | Actual FP8 row-scale bytes loaded, selected and widened, including nonzero ownership origin and bounds. | No SM90 is needed for local CPU rows. There is no `engram_gather` SM90 kernel or `engram_nvshmem_get` implementation. Ownership, peer addresses, get completion and cross-rank visibility require actual SM90/NVSHMEM execution on the Engram group. CPU indexing cannot establish them. |
| `engram_projection` | Real packed block-scaled projection agrees exactly with independently widened BF16 linear, across two tiles. | No SM90 is needed for the CPU maths. No release decoder op connects its missing gather to KV; CPU dispatch is not native SM90 task registration or a persistent-kernel operand/lifetime check. Device proof must consume real device-gathered rows. |
| `engram_gate` | Real gate consumes the packed pipeline output and agrees exactly with independent NumPy; BF16 tests also cover zero, negative and clamped dot products. | The full decoder has no HC trunk and the backend has no SM90 `engram_gate` task. Actual device execution must gate the four HC streams supplied by the decoder. Manufacturing a trunk or accepting CPU arithmetic would not prove that integration. |

Thus all four module operations have CPU proof; none intrinsically needs SM90 to
check its local arithmetic. The missing SM90 tasks, remote NVSHMEM transport and
full decoder integration remain named obligations, rather than reasons to omit
CPU work or erase a refusal. No checkpoint download, device allocation, device
kernel execution, HBM traffic measurement or performance claim was made.

Task 02 raw logs: `/data/tmp/cx3-engram-02/{portable,focused,port-removal,engram-without-mirage,module-coverage,release-coverage}.log`.
Final task 03 logs: `/data/tmp/cx3-engram-03/`.

After the rebase, the real smoke wrapper was run with an explicit Engram fixture
config made by `fixture.fixture_config(weights.release_index().config)`, and the
eight-card wrapper was exercised by its unchanged script test. Both logs contain
the named device capability refusal, then their REPORT, then these final lines
(exit 0):

```text
SMOKE-W4A8: REFUSED Engram: layer 1 lookups not measured
BENCH-W4A8: REFUSED Engram: layers 1,14 lookups not measured
```

The default release `wire --coverage` was also rechecked after the rebase and
still prints the exact 901-op refusal quoted above.

Final task 03 acceptance on the rebased source (both commands exit 0):

```sh
export TMPDIR=/data/tmp
export PATH="$PWD/.venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_HOME=/home/ckl/.cache/superinfer/cuda-12.8
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

```text
$ pytest tests/mpk -q
352 passed, 77 skipped, 2 warnings in 356.31s (0:05:56)
$ pytest -q -m portable
150 passed, 359 deselected, 2 warnings in 99.01s (0:01:39)
```

The MPK result includes the full tree-without-the-device-adapter check. The 77
skips come from existing guards; this repair adds or changes no skip or marker.
Both warnings are the existing Starlette deprecation and read-only torch buffer
warning. Port and packed-module lint, import/error lint for the changed wiring
and selection test, and `git diff --check` also pass.
