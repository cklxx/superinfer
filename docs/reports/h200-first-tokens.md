# First tokens from the Mirage persistent kernel on H200, 2026-10-26

One rented H200 (SM90, CUDA 12.4, gcc 11), python 3.12 + torch 2.8, the patched native build
(`scripts/build-mirage-native.sh`), a 4-layer fixture that satisfies the SM90 tile rules
(`docs/reports/h200-run-2026-10-26.md`). Instance destroyed after the run.

## Result

```
start 1.01s
Saved compiled kernel to: /tmp/mpk-v41-*/mpk_launcher_rank0.cpython-312-x86_64-linux-gnu.so
Finished megakernel compilation...
Finished Launching Persistent Kernel (Async)
tokens 8 wall 30.58s tok/s 0.26          # cold: includes megakernel compile + launch
backend: V41Backend
```

The server layer end to end:

```
served model: v41-4L
run 1: HTTP 200 completion_tokens 8 wall 30.44s tok/s 0.26
run 2: HTTP 200 completion_tokens 8 wall 0.02s tok/s 427.57
```

Warm decode, 128 tokens per run, one request at a time:

| run | tokens | wall | tok/s | itl p50 | itl p95 |
| --- | --- | --- | --- | --- | --- |
| 1 | 128 | 0.08 s | 1529.2 | 0.63 ms | 0.79 ms |
| 2 | 128 | 0.06 s | 2008.6 | 0.47 ms | 0.55 ms |
| 3 | 128 | 0.05 s | 2372.2 | 0.40 ms | 0.46 ms |

These numbers describe a 4-layer model with 2048 hidden, 64 experts and 512-wide everything else; they
prove the path, not the performance of V4.1. The token ids are all 0 because the weights are random.

## What it took, in order

1. `scripts/build-mirage-native.sh` (patched tree), not `build-mirage-vendor.sh` (upstream only: the
   runtime then rejects `v41_*` task names).
2. `fix/v41-rope-tables`: the plan declared `cos`/`sin` and nothing built them.
3. `fix/tma-align`: `task_type 155` (`linear_swapAB_hopper`) handed TMA a 2-byte-aligned base for narrow
   linear tiles; now tiled into 16-byte slices and refused at registration when it cannot be.
4. Runtime-only dependency gaps, each one line on the node, none of them in the repo:
   - `LD_LIBRARY_PATH` must contain the z3 the core was linked against (`libz3.so.4.16` from the build
     venv; the pip `z3-solver` in the serving venv is 5.3 and does not satisfy the soname);
   - `pip install graphviz cuda-python` for the runtime's imports;
   - `cmake >= 3.24` (the image ships 3.22).

## What is still missing for V4.1 itself

- The real released checkpoint (these are random weights at 1/40th of the depth).
- Prefix reuse: the native block table is not exposed, so every request is cache-less.
- Batch larger than one: `max_batch_size = 1` in `superinfer/engine/mpk.py`.
- A benchmark protocol fixed before the run (`docs/boot-execution.md` has one for the deepinfer engine;
  the MPK side still needs its own).
