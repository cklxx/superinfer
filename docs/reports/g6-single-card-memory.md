# The single-card W4A8 smoke: memory budget, and why the first H200 run ran out

Context: the first H200 run of `scripts/smoke-w4a8.sh` died at console line 255 with
`CUDA error at /tmp/tmpmpkvdnz2/test.cu:223: out of memory`. That came after six
`Finished Launching Persistent Kernel (Async)` lines. GPU memory had climbed from 128 to 133.9 GB.

Every number below comes from the fixture's own artifacts, with no GPU:
- its header index (`fixture.fixture_index`), mapped against the plan (`map_parameters`);
- the generated megakernel source, `test_rank0.cu`, from `wire --register-only <fixture config> --packed --compile-to DIR`
  with the protocol's 2048 + 256 positions. That source holds every buffer the init allocates, with its byte count;
- the runtime source, `persistent_kernel.cuh`, for `init_persistent_kernel`.

Measured on the H200 itself: only the 128 to 133.9 GB climb and the OOM line.

## What the protocol needs (batch 1, in 2048, out 256: 2304 positions)

| | bytes | from |
|---|---|---|
| **weights**, as the device tasks read them | **61.80 GB** (57.56 GiB) | `device_weight_bytes`: see the breakdown below |
| **KV**: 8 layers, all kinds | **2.82 MB** | `test_rank0.cu` cudaMallocs: see below |
| **workspace**: activations and scratch | 0.016 GB | `test_rank0.cu`: the 244 buffers, minus KV and copies |
| **workspace**: interleaved shared-expert gate/up copies | 0.195 GB | `test_rank0.cu`: 16 `shuffle_tensors` buffers |
| **workspace**: task and event tables, queues | about 0.02 GB | 17,871 TaskDesc of about 128 B; 256 worker queues of 8192 × 8 B; 17 scheduler queues of 4096 × 8 B |
| RoPE tables, meta tensors | 0.01 GB | the attached tensors |
| CUDA context | about 0.5 to 1 GB | not measured |
| **total** | **about 62.5 to 63 GB** | |

The weights break down as:
- FP4 expert codes: 54.36 GB;
- UE8M0 scales: 3.40 GB (FP8's row expansion included);
- BF16: 2.70 GB, of which embed and head are 1.32 GB each;
- FP8 dense codes: 1.31 GB.

The KV breaks down as:
- the eight 128-row window caches: 0.54 MB, fixed;
- the compressed records and index K: 2.28 MB at 2304 positions. That is 330 B per token for the ratio-2 source
  layer and 660 B per token for the ratio-1 source layer, so **990 B per token** in all.

**Does in 2048 fit on one H200?** Yes, by a wide margin. The protocol needs about 63 GB. MirageRuntime's budget is
0.85 × 141 GB = 119.85 GB, and the card has 141 GB. KV is not what binds:
- at 990 B per token, the 57 GB left over would hold about 57 million positions;
- an in 2048 / out 256 request uses 2.8 MB.

Nothing has to shrink: not the context, and no second card. The whole 40-layer W4A8 model (277.89 GiB) needs more
than one card, but that is about weights, not KV.

## Why the run reached 128 GB and then ran out: two defects, neither a capacity limit

**1. The weights are held twice after loading: about +62 GB, static.**
- `BoundRuntime.load_weight` uploads every checkpoint tensor on its own (`MirageRuntime._upload`, `.to(device)`).
  For the routed experts that is 384 separate tensors per layer.
- `weights.fuse_weights` then `torch.cat`s each group into one plan weight, such as a 4.5 GB expert stack, and drops
  the per-tensor parts.
- The freed parts go back to torch's caching allocator, not to the driver: nothing in `superinfer/mpk` calls
  `torch.cuda.empty_cache`. The cached blocks are the small per-expert sizes, so later 4.5 GB stacks cannot reuse
  them. So the process holds the uploads (61.8 GB, cached) and the fused weights (61.8 GB, live) at once: 123.6 GB.
- Mirage's generated init allocates with raw `cudaMalloc`, and torch's cache is invisible to it.
- 123.6 GB plus the context and the items above is about 125 to 128 GB: the 128 GB the run showed.

**2. Every request after the first leaks the whole init: about 1 GB per launch.**
- `WiredKernel.generate` calls `_reinit` for every launch after the first, and that calls `pk.init_func` again.
- `init_func` re-runs the generated `_init_persistent_kernel`. That function `cudaMalloc`s all 244 buffers again
  (0.214 GB, including the 0.195 GB gate/up copies), and `init_persistent_kernel` `gpu_malloc`s every task table and
  queue again (about 290 allocations). Only `finalize` frees them, and only once.
- The byte count is about 0.23 GB per launch.
- The observed climb was 128 to 133.9 GB over six launches, about 1 GB each. One possible explanation, not verified:
  about 535 allocations per init, each rounded up to a 2 MiB page, comes to 1.1 GB.
- Either way the growth has no bound. The protocol makes 103 launches (100 warmup plus 3 measured), so at 1 GB each
  it needs about 100 GB more than the first launch.

Both have to be fixed:
- Fixing only defect 1 starts at about 63 GB. At about 1.1 GB per launch the card is full near launch 70 of 103.
- Fixing only defect 2 starts at 128 GB, which leaves almost no headroom.

With both fixed, the run stays at about 63 GB for all 103 launches.

## The fixes

**1. Fixed: the load holds the weights once.**
- `MirageRuntime.load_weight` now uses `weights.FusedLoader`. `fused_layout` gives every mapped tensor and packed
  scale a byte range in its plan weight's one device buffer, in `fuse_weights`' order.
- Each checkpoint tensor is copied from the host straight into its range. NaN codes and scales are refused on the
  host first, and dtype conversion happens on the host.
- Fusion (`fuse_loaded`) is views of those buffers: no per-tensor device tensor exists and nothing is concatenated
  on the device.
- `tests/mpk/test_fused_load.py` shows the weights are bit-identical to `fuse_weights`' for packed and BF16
  checkpoints.

Measured with `tests/mpk/_relaunch_memory_probe.py WORK --load-fixture N [--old]` on the local SM89 card. That is
the G3 fixture at release widths and dtypes with N routed experts per layer, at 2048 + 256:

| N | path | stage | torch reserved | compared with | over |
|---|---|---|---|---|---|
| 2 | new | loaded | 4,307,550,208 | buffers 4,278,859,328 | 28.7 MB |
| 2 | new | fused (FP8 row scales expanded, RoPE tables) | 4,362,076,160 | device weight bytes 4,318,571,072 | 43.5 MB |
| 2 | old | loaded and fused | 4,970,250,240 | device weight bytes 4,318,571,072 | 651.7 MB |
| 8 | new | compiled (fused, registered, nvcc, init_func) | 5,259,657,216 | 5,221,493,504 | 38.2 MB |
| 8 | old | loaded and fused | 6,947,864,576 | 5,221,493,504 | 1.73 GB |
| 32 | new | compiled | 8,868,855,808 | 8,833,183,232 | 35.7 MB |
| 32 | old | loaded and fused | 14,835,253,248 | 8,833,183,232 | 6.00 GB |

The GPU test asserts the 2-expert rows: reserved after load and after fusion within 64 MiB of the fused bytes, and
the old path more than 4 × 64 MiB over.

Device bytes in use after compile, everything included (`cudaMemGetInfo`):
- 8 experts: 6,497,697,792;
- 32 experts: 10,106,896,384;
- per expert: 150.38 MB, against 150.49 MB of weights per expert.

So the overhead past the weights is 1.276 vs 1.274 GB: it does not grow with experts. It is the 0.96 GB of context
before the load, the generated init's 0.214 GB, and the tables. A line through the two points gives the full fixture
(384 experts):
- weights: 61,804,632,576 B (exactly `device_weight_bytes` of the full fixture);
- in use after compile: about 63.04 GB.

**That is under the 66 GB target, at about 45% of a 141 GB H200.** The old path's excess grows 178 MB per expert,
to about 69 GB at 384 experts. That is the 128 GB the H200 showed.

**2. Fixed in lead3 80f89b3:** a launch resets the request (`init_request_func`) instead of re-running `init_func`.
On this machine, its GPU probe (`test_three_launches_hold_the_first_launchs_device_bytes`) stops at the first
launch with "Error in tile TMA descriptor creation: operation not supported". The sm_90a TMA descriptors are not
supported on the SM89 card, so the launch half needs the H200.
