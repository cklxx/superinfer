# Main into lead3: merge evidence, 2026-10-26

Worktree: `/home/ckl/projects/superinfer-wt/CX1`. Branch: `merge-main-into-lead3`.
Merge parents: lead3 `b85d2f454ef9d7fe7786b5ab83617d6a28ee872a` and origin/main
`ffb06435a3252c19fee009466309ee065c91c530`.

Commands used to start the integration:

```bash
git checkout -b merge-main-into-lead3 lead3
git merge origin/main
```

Git reported textual conflicts in `scripts/bench-w4a8.sh` and
`superinfer/mpk/adapters/mirage/single_card.py`; the bench test file merged automatically.
Resolution follows `audit-main-2026-10-26.md` sections 2.1, 5.2, 6.1 and 6.2:

- Mirage declares `runs_tp_world = True` and `requires_tp_rank = True`. The port accepts an explicit
  rank, retains the capability refusal, and still refuses a request to run the device world without a
  process rank before checking adapter availability. The adapter now derives the rank plan and parameter
  map, selects its device, and passes its shard into the real runtime. The bench always uses `bind_runtime`.
- The library accepts alpha as an argument, defaulting to the existing measured 34.68 microseconds. It never
  opens an alpha report. Optional report parsing lives in the script caller `scripts/bench_w4a8.py`, selected
  by the shell wrapper, and passes a number into the library. Missing or invalid explicitly requested reports
  still fail closed. Alpha is propagated through CPU measurement and MPI worker arguments.
- Main's final bench verdict still names the layout whose summary it prints. The smoke retains lead3's
  card-labelled summary. The removed unreachable `run("bench")` branches stay removed.
- Numeric `--layout 1|8` remains in the same bench parser and report loop. It uses lead3's fixture-aware
  planning protocol and Engram REFUSED verdict. Its eight-rank CPU synthetic has three layers and seven
  collectives per token. Named `single|eight|all` keeps main's target bench, whose eight-rank CPU synthetic
  has forty layers and 81 collectives. Both describe CPU timings as synthetic measurements.
- The named target bench explicitly retains the release-derived G3 target's Engram declarations. The generated
  smoke fixture still defaults to no Engram, and explicitly supplied fixture configs remain authoritative.

No tests were deleted, skipped, or weakened to make the integration pass. All 271 pre-existing lead3 MPK/server
`test_*` functions and all of their `assert` AST expressions remain present. Main's bench assertions remain
unchanged; the alpha parser test calls its new script location. Nine new parametrized cases cover TP capability
and rank validation, the real runtime's Engram guard, injected alpha propagation, and invalid alpha refusal.

These are CPU/offline checks. They do not establish eight-GPU execution or timing. No GPU rental or release
checkpoint download was performed. The native TMA tests ran against the installed core and passed; no native
rebuild was needed.

## Static acceptance commands

```console
$ grep -n -A1 'runtime = bind_runtime' superinfer/mpk/adapters/mirage/single_card.py
219:    runtime = bind_runtime(plan, device=runtime_name, max_batch_size=1, max_model_len=protocol.prompt + protocol.out,
220-                           weights=map_parameters(index, plan), config=cfg, world=world, rank=rank)
```

```console
$ grep -n -E 'runs_tp_world|requires_tp_rank' superinfer/mpk/adapters/mirage/bind.py
200:    runs_tp_world = True  # one tensor-parallel rank per process, selected by world and rank
201:    requires_tp_rank = True  # each process owns one CUDA device and one NVSHMEM PE
```

```console
$ git ls-files superinfer | grep "[.]py$" | xargs grep -ni fake | wc -l
0
```

The following command returned 125 Python source matches, all under the adapter.
Grep also reports binary cache/native matches on stderr; those paths are under the same adapter.

```console
$ grep -rn mirage superinfer/ | grep "[.]py:"
superinfer/mpk/adapters/mirage/__init__.py:1:"""The Mirage adapter (CR-MPKRT-2): the copied mirage-project/mirage runtime behind `superinfer.mpk.port`.
superinfer/mpk/adapters/mirage/__init__.py:9:from superinfer.mpk.adapters.mirage.bind import MirageBinder
superinfer/mpk/adapters/mirage/qwen3.py:1:"""Mirage MPK device backend for `MPKEngine`, running superinfer.mpk.adapters.mirage.runtime.
superinfer/mpk/adapters/mirage/qwen3.py:14:`python -m superinfer.mpk.adapters.mirage.qwen3 MODEL_DIR [MAX_MODEL_LEN]` prints the SM90 plan without them:
superinfer/mpk/adapters/mirage/qwen3.py:42:from superinfer.mpk.adapters.mirage.runtime import RUNTIME_ROOT, load_runner
superinfer/mpk/adapters/mirage/qwen3.py:310:        mirage_home_path=str(RUNTIME_ROOT),
superinfer/mpk/adapters/mirage/qwen3.py:311:        mirage_inc_path=str(RUNTIME_ROOT / "include"),
superinfer/mpk/adapters/mirage/qwen3.py:312:        mirage_deps_path=str(RUNTIME_ROOT / "deps"),
superinfer/mpk/adapters/mirage/qwen3.py:335:    runtime: Any  # superinfer.mpk.adapters.mirage.runtime.online_pinned_runtime.OnlinePinnedRuntime API
superinfer/mpk/adapters/mirage/runtime/__init__.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/__init__.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/__init__.py:17:_mirage_root = os.path.abspath(os.path.join(_this_dir, ".."))
superinfer/mpk/adapters/mirage/runtime/_native/__init__.py:26:        _mirage_root, "build", lib_name, "release", f"lib{lib_name}.so"
superinfer/mpk/adapters/mirage/runtime/_native/global_config.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/graph_dataset.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:82:  "__mirage_launcher",
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:92:PyMODINIT_FUNC PyInit___mirage_launcher(void) {
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:118:        f"-I{os.path.join(INCLUDE_PATH, 'mirage/transpiler/runtime')}",
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:361:                profiler_result_dir, "mirage.perfetto-trace"
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:482:                    "__mirage_launcher", so_path
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:549:            previous_checkpoint = "mirage_cached_mugraphs_{:x}.json".format(
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:687:                    kernels_path=os.path.join(INCLUDE_PATH, "mirage/triton_transpiler/runtime"),
superinfer/mpk/adapters/mirage/runtime/_native/kernel.py:703:                "__mirage_launcher", best_file_path
superinfer/mpk/adapters/mirage/runtime/_native/threadblock.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/utils.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/utils.py:35:    # Reference: https://github.com/mirage-project/mirage/issues/354
superinfer/mpk/adapters/mirage/runtime/_native/version.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/visualizer.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/_native/visualizer.py:687:    file_name = "mirage_search_checkpoint.json"
superinfer/mpk/adapters/mirage/runtime/cuda_utils.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/engine/model_runner.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/kv_planner.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/model_registry.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/models/__init__.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/models/graph_builder.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/models/qwen3/builder.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/models/utils.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/mpk.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/mpk.py:137:        print("Initializing mirage_wrapper...")
superinfer/mpk/adapters/mirage/runtime/multigpu.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/online_pinned_runtime.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/speculative.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:1:# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:209:  "__mirage_launcher",
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:219:PyMODINIT_FUNC PyInit___mirage_launcher(void) {
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:255:    mirage_home_path,
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:256:    mirage_inc_path,
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:257:    mirage_deps_path,
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:297:        f"-I{mirage_inc_path}",
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:298:        f"-I{mirage_home_path}",
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:299:        f"-I{os.path.join(mirage_inc_path, 'mirage/persistent_kernel')}",
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:300:        f"-I{os.path.join(mirage_deps_path, 'cutlass/include')}",
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:301:        f"-I{os.path.join(mirage_deps_path, 'cutlass/tools/util/include')}",
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:302:        f"-I{os.path.join(mirage_deps_path, 'json/include')}",
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:2378:    # scripts/mirage-native-patches/0001-v41-sm90-glue-tasks.patch. Hopper builds only: tasks/hopper/task_header.cuh
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:2527:    # scripts/mirage-native-patches/0004-v41-sm90-packed-operand-tasks.patch (TaskType 176, 177).
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:3535:            mirage_home_path=MIRAGE_HOME_PATH,
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:3536:            mirage_inc_path=INCLUDE_PATH,
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:3537:            mirage_deps_path=DEPS_PATH,
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:3567:        spec = importlib.util.spec_from_file_location("__mirage_launcher", so_path)
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:3703:        spec = importlib.util.spec_from_file_location("__mirage_launcher", so_path)
superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py:3801:                stem = f"mirage_{self.mpi_rank}"
superinfer/mpk/adapters/mirage/budget.py:3:    python -m superinfer.mpk.adapters.mirage.budget <model-dir | config.json> [--max-model-len 4096] [--budget-gb 66]
superinfer/mpk/adapters/mirage/budget.py:32:    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
superinfer/mpk/adapters/mirage/run_preflight.py:9:from superinfer.mpk.adapters.mirage import wire
superinfer/mpk/adapters/mirage/run_preflight.py:10:from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION
superinfer/mpk/adapters/mirage/run_preflight.py:11:from superinfer.mpk.adapters.mirage.single_card import release_cut
superinfer/mpk/adapters/mirage/bind.py:4:torch nor the copied runtime; `MirageRuntime.__init__` and `_mirage_unavailable` do.
superinfer/mpk/adapters/mirage/bind.py:16:NAME = "mirage"
superinfer/mpk/adapters/mirage/bind.py:18:_MIRAGE_MODULE = "superinfer.mpk.adapters.mirage.runtime.persistent_kernel"
superinfer/mpk/adapters/mirage/bind.py:22:    """The copied Mirage runtime (`superinfer/mpk/adapters/mirage/runtime`) on one CUDA device, wired by `wire.wire_plan`.
superinfer/mpk/adapters/mirage/bind.py:32:    name = "mirage"
superinfer/mpk/adapters/mirage/bind.py:35:        from superinfer.mpk.adapters.mirage import wire
superinfer/mpk/adapters/mirage/bind.py:136:def _mirage_unavailable(runtime_root: Path) -> str | None:
superinfer/mpk/adapters/mirage/bind.py:154:    from superinfer.mpk.adapters.mirage.runtime import RUNTIME_ROOT
superinfer/mpk/adapters/mirage/bind.py:164:    from superinfer.mpk.adapters.mirage import wire
superinfer/mpk/adapters/mirage/bind.py:204:        return _mirage_unavailable(Path(runtime_root) if runtime_root is not None else default_runtime_root())
superinfer/mpk/adapters/mirage/bind.py:223:        from superinfer.mpk.adapters.mirage import qwen3
superinfer/mpk/adapters/mirage/single_card.py:3:    python -m superinfer.mpk.adapters.mirage.single_card smoke [--fixture DIR] [--dry-run]   # scripts/smoke-w4a8.sh
superinfer/mpk/adapters/mirage/single_card.py:4:    python -m superinfer.mpk.adapters.mirage.single_card bench [--fixture DIR] [--model DIR] [--dry-run]
superinfer/mpk/adapters/mirage/single_card.py:59:from superinfer.mpk.adapters.mirage.bind import HBM_FRACTION
superinfer/mpk/adapters/mirage/single_card.py:200:    """Load `model` on `runtime_name` ("mirage" or "cpu"), run `protocol`, return the report."""
superinfer/mpk/adapters/mirage/single_card.py:210:    if runtime_name == "mirage" and world == 1:
superinfer/mpk/adapters/mirage/single_card.py:211:        from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu
superinfer/mpk/adapters/mirage/single_card.py:221:    take = rank_loader(runtime, plan, rank, world) if runtime_name == "mirage" and world > 1 else runtime.load_weight
superinfer/mpk/adapters/mirage/single_card.py:228:    device = runtime_name == "mirage"
superinfer/mpk/adapters/mirage/single_card.py:320:    wanted += ["peak_hbm_bytes"] if runtime == "mirage" else []
superinfer/mpk/adapters/mirage/single_card.py:368:    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
superinfer/mpk/adapters/mirage/single_card.py:394:    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes
superinfer/mpk/adapters/mirage/single_card.py:452:        importlib.import_module("superinfer.mpk.adapters.mirage.runtime.persistent_kernel")
superinfer/mpk/adapters/mirage/single_card.py:467:    from superinfer.mpk.adapters.mirage import wire
superinfer/mpk/adapters/mirage/single_card.py:529:    from superinfer.mpk.adapters.mirage import wire
superinfer/mpk/adapters/mirage/single_card.py:530:    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes, packed_refusal
superinfer/mpk/adapters/mirage/single_card.py:588:    p = argparse.ArgumentParser(prog=f"python -m superinfer.mpk.adapters.mirage.single_card {kind}")
superinfer/mpk/adapters/mirage/single_card.py:603:            report = measure(model, base, runtime_name="mirage")
superinfer/mpk/adapters/mirage/single_card.py:604:            reason = judge(report, base, runtime="mirage")
superinfer/mpk/adapters/mirage/single_card.py:639:    from superinfer.mpk.adapters.mirage import wire
superinfer/mpk/adapters/mirage/single_card.py:640:    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes, packed_refusal
superinfer/mpk/adapters/mirage/single_card.py:752:    from superinfer.mpk.adapters.mirage import wire
superinfer/mpk/adapters/mirage/single_card.py:772:        command = [launcher, "-n", "8", sys.executable, "-m", "superinfer.mpk.adapters.mirage.single_card", "bench-rank", "--model", str(model.resolve()),
superinfer/mpk/adapters/mirage/single_card.py:800:        report = measure(a.model, protocol, runtime_name="mirage", world=world, rank=rank, barrier=comm.Barrier,
superinfer/mpk/adapters/mirage/single_card.py:802:        reason = judge(report, protocol, runtime="mirage", collectives=81)
superinfer/mpk/adapters/mirage/single_card.py:857:            report = {"protocol": asdict(protocol), "engine": ENGINE, "runtime": "cpu" if a.dry_run else "mirage",
superinfer/mpk/adapters/mirage/single_card.py:888:                    measured = measure(ensure_fixture(a.fixture), protocol, runtime_name="mirage", alpha=alpha)
superinfer/mpk/adapters/mirage/single_card.py:899:                reason = judge(report, protocol, runtime="cpu" if a.dry_run else "mirage",
superinfer/mpk/adapters/mirage/wire.py:6:    python -m superinfer.mpk.adapters.mirage.wire --smoke DIR [--tokens 8]   # docs/mpk-v41-run.md "First smoke"
superinfer/mpk/adapters/mirage/wire.py:7:    python -m superinfer.mpk.adapters.mirage.wire --register-only DIR|CONFIG  # no GPU: every op registered natively
superinfer/mpk/adapters/mirage/wire.py:13:Kernel facts are from the copied runtime (`superinfer/mpk/adapters/mirage/runtime`, mirage 63af900); line numbers are
superinfer/mpk/adapters/mirage/wire.py:22:  registered natively by scripts/mirage-native-patches/0001-v41-sm90-glue-tasks.patch (graph.cc, task_register.cc,
superinfer/mpk/adapters/mirage/wire.py:31:  scripts/mirage-native-patches/0002-v41-sm90-front-end-tasks.patch (TaskType 171-175). They were checked against
superinfer/mpk/adapters/mirage/wire.py:194:def require_engram_support(plan: Any, *, adapter: str = "mirage") -> None:
superinfer/mpk/adapters/mirage/wire.py:217:    elif adapter == "mirage":
superinfer/mpk/adapters/mirage/wire.py:647:    from superinfer.mpk.adapters.mirage.runtime.multigpu import AllReduceStrategy_NvshmemTile
superinfer/mpk/adapters/mirage/wire.py:973:    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu
superinfer/mpk/adapters/mirage/wire.py:994:    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm
superinfer/mpk/adapters/mirage/wire.py:1022:    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu
superinfer/mpk/adapters/mirage/wire.py:1032:        bind_runtime(plan, device="mirage", max_batch_size=1, max_model_len=len(prompt) + tokens,
superinfer/mpk/adapters/mirage/wire.py:1039:    runtime = bind_runtime(head, device="mirage", max_batch_size=1, max_model_len=len(prompt) + tokens,
superinfer/mpk/adapters/mirage/wire.py:1075:    ok = runtime.metrics()["runtime"] == "mirage"
superinfer/mpk/adapters/mirage/wire.py:1229:    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm
superinfer/mpk/adapters/mirage/wire.py:1277:    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu
superinfer/mpk/adapters/mirage/wire.py:1307:            from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm
superinfer/mpk/adapters/mirage/wire.py:1391:    from superinfer.mpk.adapters.mirage.runtime._native.utils import get_configurations_from_gpu
superinfer/mpk/adapters/mirage/wire.py:1477:    p = argparse.ArgumentParser(prog="python -m superinfer.mpk.adapters.mirage.wire", description=__doc__.splitlines()[0])
```

## Preserved lead3 files

- `superinfer/server/args.py`: byte-for-byte identical to lead3.
- `superinfer/mpk/builders/engram_subset.py`: byte-for-byte identical to lead3.
- `superinfer/mpk/adapters/mirage/run_preflight.py`: byte-for-byte identical to lead3.
- `superinfer/mpk/builders/weights.py`: byte-for-byte identical to lead3.
- `scripts/mirage-native-patches/0007-linear-swapab-allocation-base.patch`: byte-for-byte identical to lead3.
- `superinfer/mpk/adapters/mirage/runtime/include/mirage/persistent_kernel/tma.cuh`: byte-for-byte identical to lead3.
- `superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py`: byte-for-byte identical to lead3.
- `superinfer/mpk/adapters/mirage/runtime/tasks/hopper/linear_swapAB_hopper.cuh`: byte-for-byte identical to lead3.
- `tests/mpk/test_tma_native_plan.py`: byte-for-byte identical to lead3.
- `docs/STATUS.md`: byte-for-byte identical to lead3.

`wire.py` retains its lead3 Engram/TMA behavior; its only incoming changes are main's TP shard argument,
shard ownership validation, and passing that shard to `_register`.

## Test acceptance

All commands used this environment:

```bash
export TMPDIR=/data/tmp
export CUDA_HOME=/home/ckl/.cache/superinfer/cuda-12.8
export LD_LIBRARY_PATH=$CUDA_HOME/lib64
```

```console
$ LD_LIBRARY_PATH=$CUDA_HOME/lib64 .venv/bin/python -m pytest -q -m portable
........................................................................ [ 57%]
......................................................                   [100%]
=============================== warnings summary ===============================
.venv/lib/python3.12/site-packages/starlette/testclient.py:45
  /home/ckl/projects/superinfer-wt/CX1/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

tests/mpk/test_fused_load.py::test_the_loaded_weights_equal_fuse_weights_and_are_views_of_one_buffer_per_part[packed]
  /home/ckl/projects/superinfer-wt/CX1/superinfer/mpk/builders/weights.py:536: UserWarning: The given buffer is not writable, and PyTorch does not support non-writable tensors. This means you can write to the underlying (supposedly non-writable) buffer using the tensor. You may want to copy the buffer to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_new.cpp:1556.)
    host = torch.frombuffer(data, dtype=getattr(torch, self._TORCH[dtype]))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
126 passed, 334 deselected, 2 warnings in 115.44s (0:01:55)
```

```console
$ .venv/bin/python -m pytest tests/mpk -q
ss...................................................................... [ 18%]
........................................ssssssssssssssssssssssssssssssss [ 37%]
sssssssssssssssssssss............................ssssssssssssssssssss... [ 56%]
.......................................s........................s....... [ 75%]
........................................................................ [ 94%]
....................                                                     [100%]
=============================== warnings summary ===============================
.venv/lib/python3.12/site-packages/starlette/testclient.py:45
  /home/ckl/projects/superinfer-wt/CX1/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

tests/mpk/test_fused_load.py::test_the_loaded_weights_equal_fuse_weights_and_are_views_of_one_buffer_per_part[packed]
  /home/ckl/projects/superinfer-wt/CX1/superinfer/mpk/builders/weights.py:536: UserWarning: The given buffer is not writable, and PyTorch does not support non-writable tensors. This means you can write to the underlying (supposedly non-writable) buffer using the tensor. You may want to copy the buffer to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_new.cpp:1556.)
    host = torch.frombuffer(data, dtype=getattr(torch, self._TORCH[dtype]))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
303 passed, 77 skipped, 2 warnings in 345.20s (0:05:45)
```

```console
$ .venv/bin/python -m pytest tests/server -q
........................ssssssssssssssss.sss......ss.................... [ 90%]
........                                                                 [100%]
=============================== warnings summary ===============================
.venv/lib/python3.12/site-packages/starlette/testclient.py:45
  /home/ckl/projects/superinfer-wt/CX1/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
59 passed, 21 skipped, 1 warning in 19.84s
```

The seven additional portable passes are main's KV reuse tests. MPK adds main's 37 cases (23 bench, seven speculative report, seven KV reuse) and nine new regression cases to lead3's 257 passes; the 77 existing device skips remain unchanged.

Focused confirmation of the two reconciled bench interfaces:

```console
$ .venv/bin/python -m pytest tests/mpk/test_bench_layouts.py tests/mpk/test_bench_w4a8.py -q
....................................                                     [100%]
36 passed in 94.14s (0:01:34)
```

Native TMA plan confirmation (also included in the final full MPK result above):

```console
$ .venv/bin/python -m pytest tests/mpk/test_bench_w4a8.py::test_bench_two_cpu_layouts_emit_the_smoke_fields_and_the_measured_alpha tests/mpk/test_single_card.py::test_the_dry_run_passes_with_every_g6_field tests/mpk/test_tma_native_plan.py -q
......                                                                   [100%]
6 passed in 19.21s
```
