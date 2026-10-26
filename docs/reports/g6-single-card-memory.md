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

## The fixes (not made in this commit)

**1. Load without the second copy.** Either:
- call `torch.cuda.empty_cache()` after each fused group in the device path, which bounds the peak at the weights
  plus one group (about 4.5 GB); or
- upload each group straight into a preallocated plan-weight buffer.

This is CPU-checkable on the SM89 card with a 2-expert fixture: `memory_reserved` after fusion ≈ the fused bytes.

**2. Initialise once.** Either:
- reset the request state (the meta tensors, the event counters, the queue heads) without calling `init_func`
  again; or
- patch the runtime (a fifth native patch, after 0004) to free the previous init's buffers before allocating.

The first changes the copied runtime's request path. The second is a native patch, and it can be proven offline
by counting allocations, but the launch still needs the H200.
