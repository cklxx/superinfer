# Integrated records, 2026-10-27

The following dated snapshots preserve both capability lines. Historical statements describe their parent revisions.

## Lead3 snapshot, 2026-10-27 (d3deae5)

# KV block reuse on the MPK path

CPU audit of `cx-kv`, starting at `5066503`, 2026-10-26. The finding is that the entire
single-request KV working set fits in H200 L2: **6,504,960 B for the 40-layer model,
2,821,632 B for the eight-layer smoke**. Weight streaming can still evict it.
Preserve its device allocations and request ownership; an L2 persistence hint is
plausible, but the bandwidth-only benefit is about **5.49 / 1.07 microseconds per
step**, respectively, under the stable synthetic trace below. This is arithmetic,
not a GPU performance or physical cache-hit measurement.

## Source facts and the two different reuse boundaries

All paths below are relative to the repository root.

| Fact checked in this worktree | Evidence |
|---|---|
| Engine default batch is 1; one token per request per step | `superinfer/engine/mpk.py:37`, `:62-77`; default is not a universal engine batch restriction |
| The wired V4.1 adapter enforces batch 1 | `superinfer/mpk/adapters/mirage/bind.py:56-58` |
| Page size is 64; 2304 positions reserve 36 native token pages | `superinfer/mpk/adapters/mirage/wire.py:51`, `:996-1004`; `runtime/persistent_kernel.py:478-491` stores the capacity and page/group size |
| Page metadata is already allocated on the device | `wire.py:913-925`; native queues allocated in `runtime/include/mirage/persistent_kernel/persistent_kernel.cuh:1772-1775` |
| Native pages survive successive device iterations | the same header `:411-436` copies the old page IDs and allocates only the new suffix |
| One offline launch executes prefill and the greedy continuation | `wire.py:851-856`, `:903-910`; `bind.py:115-120` serves subsequent engine steps from that continuation |
| A new launch resets request/page ownership, without reallocating buffers | `wire.py:873-890`; native header `:173-187`, `:1609-1612` |
| No engine block allocator/retention interface exists | `engine/mpk.py:62-77`; `superinfer/mpk/port.py:48-58` has prefill/decode/free but no block snapshot |
| DeepInfer prefix enablement still refuses before loading | `superinfer/engine/deepinfer_adapter.py:619-625` |
| Native Sequence block storage exists, but is not exposed as a Python property | `csrc/engine/sequence.hpp:206`; `csrc/engine/pybind_sequence.cpp:113-137` exposes cache counters/checkpoints, not `block_table` |
| `SequenceMetadata` accepts a block table, but does not expose its allocator-owned table | constructor argument at `pybind_sequence.cpp:139-153`; properties at `:154-168` |

Thus **within-request reuse already exists**. KV is produced on the device; it is
not re-uploaded from the CPU on each engine token. Cross-request prefix retention
is a separate missing ownership/checkpoint facility. The earlier statement about
the inaccessible native block table remains true, with the Metadata-constructor
qualification above. Exposing a vector alone would not make prefix retention safe.

One further qualification matters: the wired indexer scans the **compiled** number
of pages and supplies a **compile-time** `num_valid`, rather than the current
prefix length (`wire.py:523-540`, `runtime/tasks/hopper/v41_index_hopper.cuh:13-21`).
Consequently its current traffic is constant at the 2304-position capacity. Before
the last iteration it can score unwritten future index rows. This audit does not
repair that pinned implementation or certify its output. The valid-prefix reuse
oracle below describes the proposed validity contract; the current wired read
budget is reported separately.

## Recomputed storage, from config and actual sparse plan buffers

Input: `tests/server/models/checkpoints/deepseek_v4_1/config.json`, `text_config`:
40 decoder layers, one shared K=V head, head_dim 512, RoPE width 64 **within** the
512 lanes, window 128, index_topk 512, index head dimension 128. There is no extra
64-lane key and no separate V copy in this sparse format. The stored record is
512 E4M3 bytes plus 512/32 UE8M0 scale bytes = **528 B**
(`builders/v41_attention.py:95-97`, `wire.py:554-592`). Index-K is 128 E4M3 bytes
plus one FP32 scale = **132 B**. Index head count 32 is a query dimension, not
32 separate cached key heads.

The full model has KV/index-K storage owners **2, 8, 14 (C2)** and **20 (C1)**.
Later layers borrow their nearest owner's compressed cache; every layer has its
own window. Additional index-query sources do not allocate more index-K caches.
The smoke takes release layers `(0,1,2,3,20,21,24,25)`, renumbered 0..7
(`builders/fixture.py:42-79`): only one C2 and one C1 storage owner remain.

```
record + index record = 528 + 132 = 660 B/compressed token
smoke growth = (1/2 + 1) * 660 = 990 B/input token
full growth  = (3/2 + 1) * 660 = 1650 B/input token
smoke windows = 8 * 128 * 528 = 540,672 B = 0.540672 decimal MB
full windows  = 40 * 128 * 528 = 2,703,360 B = 2.703360 decimal MB
```

**990 B/token and 0.54 MB match the old report's eight-layer scope, not all 40
release layers.** At 2048 positions, C2 has 16 pages and C1 32. At the plan's 2304
capacity, C2 has 18 and C1 36. A KV page costs 64*528 = **33,792 B**; an index page
(code and scale arrays counted together) costs 64*132 = **8,448 B**.

| Storage | Full 40 layers | Smoke 8 layers |
|---|---:|---:|
| Windows, fixed | 2,703,360 B / 80 KV pages | 540,672 B / 16 KV pages |
| Compressed KV + index-K, at 2048 | 3,379,200 B / 160 pages | 2,027,520 B / 96 pages |
| Total at 2048 | 6,082,560 B / 240 pages | 2,568,192 B / 112 pages |
| Compressed KV + index-K, allocated at 2304 | 3,801,600 B / 180 pages | 2,280,960 B / 108 pages |
| Total allocated at 2304 | **6,504,960 B / 260 pages** | **2,821,632 B / 124 pages** |

Here a source's KV and index pages are distinct; its index code/scale pair counts
as one logical index page, despite being two allocations today. Capacity counts
exclude the tiny compressor state and transient dequantized rows/attention scratch.
Do not use `GraphPlan.kv_cache_bytes` for this calculation: at 2304 it still says
188,743,680 B full / 37,748,736 B smoke, using the generic dense two-BF16-cache
formula (`builders/deepseek_v4_1.py:725-728`). The oracle sizes the emitted sparse
`kv_compress`, `index_k_store`, and `swa_kv_store` buffers instead.

## The reuse map, every layer and every step

Convention: output step `d=0..255` samples from a prefix of **n=2048+d** tokens;
the final forward consumes 2303 tokens and emits token 2304. The plan reserves
2304 positions. An uncounted predecessor at n=2047 supplies the warm state. This
includes the first output at the end of prefill; there are 255 later forwards.
A strictly post-prefill 256-forward convention would instead use n=2049..2304.

For every layer, read the last 128 logical window tokens `[n-128,n)`. They live
in a physical ring, slot `token % 128`: **two physical 64-row pages every step**,
not a growing sequence table. 127 logical records were read in the preceding
step; one is newly written. A logical token-page view would cross three pages
when unaligned, but those are not the two physical window pages used here.

For sparse layers the **synthetic stable-spread** gather is 512 historical
compressed positions `stride*j`, j=0..511: stride=2 for C2, stride=4 for C1. These
are valid throughout the trace and span compressed pages 0..15 / 0..31. The
previous step selected the same 512 rows. This is a reproducible test sequence,
not a measured model top-k. The actual sequence depends on index-query values;
this repository provides no 256-step top-k trace from which to claim a model hit
ratio. For arbitrary top-k, adjacent selected-row overlap can range from zero to
512, even if every page ID overlaps.

Only index-source layers also scan the valid index-K prefix `[0,floor(n/r))`,
where r is the compression ratio. Put `m=floor(n/r)`, `m0=floor((n-1)/r)`,
`p=ceil(m/64)`, `p0=ceil(m0/64)`. That contributes p index pages, p0 previous
pages, m records, m0 previous records and 132*m payload bytes. C2 grows on even n;
C1 grows on every step. Current wired scans instead read all allocated 18/36
pages, including the future suffix.

| Release layers | Compressed KV owner | Top-k owner | Layers also scanning index-K |
|---|---|---|---|
| 0..1 | none | none | none |
| 2..7 | 2, C2 | 2 | 2 |
| 8..13 | 8, C2 | 8 | 8 |
| 14..19 | 14, C2 | 14 | 14 |
| 20..23 | 20, C1 | 20 | 20 |
| 24..27 | 20, C1 | 24 | 24 |
| 28..31 | 20, C1 | 28 | 28 |
| 32..35 | 20, C1 | 32 | 32 |
| 36..39 | 20, C1 | 36 | 36 |

These formulas give the exact numbers for **each** of the 256 steps in each
layer; the test checks all 10,240 full-model layer/step pairs and 2,048 smoke
pairs against the plan. A reproducible JSON dump is available with `--trace` below.

| Layer class | Pages touched / previous pages | Records / previous records | Bytes read with no caching | Bytes absent from previous reads |
|---|---|---|---:|---:|
| Window-only, L0..1 | 2 / 2 | 128 / 127 | 67,584 | 528 |
| C2, no local indexer (15 layers) | 18 / 18 | 640 / 639 | 337,920 | 528 |
| C2, local indexer (L2,8,14) | 18+p / 18+p0 | 640+m / 639+m0 | 337,920+132*m | 528+132*(m-m0) |
| C1, no local indexer (15 layers) | 34 / 34 | 640 / 639 | 337,920 | 528 |
| C1, local indexer (L20,24,28,32,36) | 34+p / 34+p0 | 640+m / 639+m0 | 337,920+132*m | 660 |

The smoke classes are window-only (2), C2 with/without indexer (1 each), and C1
with/without indexer (2 each). Its KV owners are fixture L2,4; its index-query
sources are fixture L2,4,6. Read identity includes cache kind and storage owner;
borrowing layers do not create extra physical allocations.

Full-model totals at **any** step are:

```
records(n) = 40*128 + 38*512 + 3*floor(n/2) + 5*n
no_cache(n) = 12,976,128 + 132*(3*floor(n/2) + 5*n) B
missing(n) = 40*528 + 132*(5 + 3*[n even]) = 21,780 / 22,176 B
pages(n) = 80 + 18*16 + 20*32 + 3*ceil(floor(n/2)/64) + 5*ceil(n/64)
```

For the smoke replace 40,38,3,5 with 8,6,1,2 and 12,976,128 with 2,162,688;
compressed-page accesses are `2*16+4*32`. Its missing payload is 4,488 / 4,620 B.
Sums count each consuming layer's accesses, including repeated accesses to shared
owners; storage capacity counts each owner once. The oracle credits only the
previous step's reads by that same layer, leaving additional within-step sharing
and device writes uncredited.

| Step d / n | Full pages / previous | Full no-cache B | Full missing B | Smoke pages / previous | Smoke no-cache B | Smoke missing B |
|---|---:|---:|---:|---:|---:|---:|
| 0 / 2048 | 1216 / 1216 | 14,733,312 | 22,176 | 256 / 256 | 2,838,528 | 4,620 |
| 1 / 2049 | 1221 / 1216 | 14,733,972 | 21,780 | 258 / 256 | 2,838,792 | 4,488 |
| 2 / 2050 | 1224 / 1221 | 14,735,028 | 22,176 | 259 / 258 | 2,839,188 | 4,620 |
| 65 / 2113 | 1229 / 1224 | 14,788,884 | 21,780 | 261 / 259 | 2,859,912 | 4,488 |
| 129 / 2177 | 1234 / 1229 | 14,843,796 | 21,780 | 263 / 261 | 2,881,032 | 4,488 |
| 130 / 2178 | 1237 / 1234 | 14,844,852 | 22,176 | 264 / 263 | 2,881,428 | 4,620 |
| 193 / 2241 | 1242 / 1237 | 14,898,708 | 21,780 | 266 / 264 | 2,902,152 | 4,488 |
| 255 / 2303 | 1242 / 1242 | 14,951,904 | 21,780 | 266 / 266 | 2,922,612 | 4,488 |

At all other steps every page was touched by its predecessor. New index pages
appear at d=1,65,129,193 (C1) and d=2,130 (C2). SWA pages and the synthetic
compressed gather pages overlap at every step, including those boundaries.

| 256-step, access-weighted result | Full | Smoke |
|---|---:|---:|
| Page hits / page accesses | 315,590 / 315,616 = **99.991762%** | 67,178 / 67,188 = **99.985116%** |
| Record hits / record accesses | 9,899,392 / 9,911,296 = **99.879895%** | 2,438,144 / 2,440,832 = **99.889874%** |
| No-cache payload, mean B/step | **14,842,608** | **2,880,570** |
| Previous-step missing payload, mean B/step | **21,978** | **4,554** |
| Missing payload, total B | 5,626,368 | 1,165,824 |
| Missing payload if first step is cold, total B | 20,337,504 | 3,999,732 |

For the **current wired fixed-capacity index scan**, the no-cache total is
constant **14,952,960 B/step full / 2,923,008 B/step smoke**. It is gather bytes
plus `(3*18+5*36)*64*132` / `(18+2*36)*64*132`. This is independent of which valid
512 rows top-k chooses. All wired index pages overlap across device iterations;
the synthetic gather/window pages also overlap, so that particular page-address
trace would report 100% warm page overlap. It cannot establish valid record hits
in its unwritten suffix.

All byte counts above are **KV/index stored payload**, counting each requested
record once per consuming layer. They are not literal load-instruction bytes,
whole-page transfers, or measured HBM transactions. They omit weights, queries,
top-k logits/IDs, dequantized BF16 rows, scratch, sector rounding, and eviction.
Repeated scale loads can be served by the same cache sectors. Newly produced
rows are conservatively charged as missing even though their device stores can
already populate L2. KV allocation capacity is not per-step bandwidth.

As an adverse test, alternate disjoint gathers `stride*j+(d%2)` from d=1 onward.
The page hit ratios stay **identical**, but record overlap falls to
**49.823071% full / 67.795899% smoke**, with mean missing payload
**10,254,618 / 1,620,234 B/step**. This is a previous-demand oracle: retaining
entire physical pages or more than one prior step could serve additional rows.
It explicitly prevents interpreting a page hit as proof of a record/cache hit.

## H200 L2 arithmetic and the persistence window

Published hardware source: NVIDIA DevTech, *Introduction to CUDA Performance
Optimization*, GTC March 18, 2024, **slide 44, “Memory Hierarchy — NVIDIA H200
SXM”** explicitly lists **50 MiB L2**, or **52,428,800 B**:
[original NVIDIA slides, page 44](https://developer-blogs.nvidia.com/wp-content/uploads/2024/08/CUDA-Programming-and-Optimization.pdf#page=44).
Slide 4 also labels H200 SXM and 50 MB L2. The slide-44 binary unit is used here;
no laptop `nvidia-smi`, CUDA device query, or GPU execution was used.

At the stable trace's peak the distinct hot pages are full: 80 window + 80
compressed + 90 index = **250 pages / 6,167,040 B**; smoke: 16 + 48 + 54 =
**118 pages / 2,618,880 B**. Deduplication is by storage owner, not consuming
layer. Even all reserved pages fit: **260 / 124**, respectively. Their complete
arenas occupy **12.4072% / 5.3818%** of 50 MiB. Capacity division would fit **8
full arenas or 18 smoke arenas**, before competing data. The complete arena is
safer than moving a persistence window to each step's sparse selection and also
covers arbitrary top-k choices at this context length.

A future adapter can allocate one contiguous KV arena with views for each
layer's window and each source's compressed/index arrays, and apply one
`cudaAccessPolicyWindow` to that arena on the **actual persistent-kernel launch
stream**. The native runtime hardcodes split worker/scheduler mode
(`runtime/include/mirage/persistent_kernel/persistent_kernel.cuh:1800`), creates
private streams (`:1936-1940`), and launches data-reading tasks on
`global_runtime_config.worker_stream` (`:1996-2000`). Setting only the Python
current stream window would therefore miss those tasks. A small upstream native
setter must apply the policy to that worker stream; it is not currently exposed
through `PersistentKernel.__call__` (`runtime/persistent_kernel.py:3765-3783`).
The arena base and length cover 6,504,960 / 2,821,632 B of KV, not the
61.8 GB smoke weights or transient rows. Current buffers are separate allocations,
so one stream window cannot select their disjoint ranges. Merely taking their
lowest and highest addresses could accidentally include weights.

Use `cudaGetDeviceProperties` on the eventual H200 to check
`persistingL2CacheMaxSize` and `accessPolicyMaxWindowSize`, then request a set-aside
with `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, arena_bytes)` only if it
fits both limits. Set `hitRatio=1.0`, `hitProp=cudaAccessPropertyPersisting`, and
`missProp=cudaAccessPropertyStreaming` for this small arena. The stream's access
window marks accesses eligible for persistence; **it does not preload, lock, or
guarantee pinning of every cache line**. The 50 MiB total does not prove either
API limit. If unavailable, use normal caching and report that outcome. MIG
disables the set-aside; MPS configures it through the server. Reset the window
when the arena is retired. These semantics and limits are documented in
[NVIDIA CUDA Programming Guide 12.6.3, sections 3.2.3.1–3.2.3.8](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#device-memory-l2-access-management).
The existing pinned runtime has no such policy installed by this change.

Using **2.7 decimal TB/s = 2,700,000 B/microsecond**, the measured bandwidth
supplied by the brief (no independent bandwidth artifact was found here):

```
Full:  no-cache 14,842,608 / 2,700,000 = 5.497262 us/step
       missing     21,978 / 2,700,000 = 0.008140 us/step
       saved  14,820,630 / 2,700,000 = 5.489122 us/step
Smoke: no-cache  2,880,570 / 2,700,000 = 1.066878 us/step
       missing      4,554 / 2,700,000 = 0.001687 us/step
       saved   2,876,016 / 2,700,000 = 1.065191 us/step
```

The current wired payload would cost **5.538133 / 1.082596 us/step** at that rate
if fetched entirely from HBM. One cold arena fill costs **2.409244 / 1.045049 us**
of HBM service, not a copy every step. These are removable HBM-service terms in
an ideal retention scenario, not a measured latency reduction: L2 service still
costs time and can overlap with computation. The multi-GB weight stream, cache
associativity, and the persistence API determine how much is actually retained.
The adverse previous-demand trace saves only **1.699256 / 0.466791 us/step**.

## Smallest block-table interface proposal

Keep `Engine.execute_step(batch)`, its return values, and max_batch_size unchanged.
Add an **optional** capability beside `Runtime` in `superinfer/mpk/port.py`, consumed
by `engine/_mpk_v41.py` and implemented by `adapters/mirage/bind.py`, conceptually:

```python
retain_blocks(slot, *, request_epoch, cached_tokens, blocks: Sequence[BlockRef]) -> None
# BlockRef = (kind, source_layer, logical_page, physical_page, generation, valid_rows)
```

The engine identifies the request/slot and last committed cached-token prefix;
the adapter owns tensor storage, source mapping, page generations and bounds.
The same table must drive every reader/writer, not just an L2 hint. Use immutable
snapshots from an adapter-owned allocation table, never caller-provided raw GPU
pointers. Validate the whole snapshot before changing state; invalid epochs,
source/ratio mismatches, missing prefix pages, recycled physical pages, or a
cached length beyond committed rows must reject without mutating the active
request. `free(slot)` invalidates its epoch; pin references until its in-flight
launch completes. The cache identity includes model/weights, dtype/layout, RoPE
configuration and token prefix. A different request defaults to a cold snapshot.
Full immutable pages may be retained; partial compressed tails need valid-row
counts, while window-ring overwrites need token ranges/generations. C2 compressor
state and the rolling window require matching checkpoints; valid pages alone
cannot resume the model.

For today's MPK **the minimal usable version is same-allocation, same-request,
identity mapping**: the adapter preserves existing arrays and, with the native
worker-stream hook described above, attaches the arena policy once per offline
launch. The host cannot send a retention call for every
device iteration: prefill plus decode is one launch. The native allocator already
preserves old pages internally. Cross-request retention/remapping needs a later
upstream runtime change: seed ownership/lengths without `init_request_resources`
resetting them and make the sparse kernels consume the table. Their current
gather/compressor/index-store address arithmetic is linear in logical slots
(`runtime/tasks/hopper/v41_kv_gather_hopper.cuh:15-25,64-69`,
`v41_index_k_store_hopper.cuh:56-73`, `v41_kv_compress_hopper.cuh:69-72`), so exposing
native `paged_kv_indices` alone would not enable arbitrary physical remapping.
Dynamic valid-prefix index bounds must also replace the frozen `num_valid`.
These changes are **proposed, not implemented**; pinned runtime files are untouched.

An optional capability preserves CPU/other adapters and the frozen public engine
seam. Making it mandatory on `Runtime`, adding a required `execute_step` argument,
or calling it as though the offline launch were a host-controlled token loop
would break the current seam/smoke path.

The single-card smoke does 100 warmup and 3 measured requests. Its existing
request reset must remain the default. Blindly trusting retained physical IDs
would let a new request reuse old window rows; skipping a C2 write would lose its
two-token pooling state; reusing a generic 36-page token table for compressed
storage would confuse C2's 18 pages and C1's 36. Those errors can change the first
32 output IDs, determinism, and output length checks. Keeping a prefix without
restoring history, step, valid lengths, and checkpoints similarly breaks resume.
Allocating a replacement KV arena every request would reintroduce memory growth;
allocate once and use views instead. A persistence hint itself must not alter
tokens. No GPU smoke pass is claimed here.

## CPU proof and reproduction

`scripts/kv_reuse.py` implements only the arithmetic oracle.
`tests/mpk/test_kv_reuse.py` runs its CLI as a black box on both config scopes,
loads every layer/step from JSON, and independently checks the counts against
actual sparse plan shapes. It also tests disjoint gathers, ring overwrite,
request reset, storage-owner separation, capacity, cold start, and bandwidth
arithmetic. The synthetic test asserts the proposal, not device L2 behavior.

Every shell command begins with the required TMPDIR export. Use the existing
project environment; no installs, GPU use or rental:

```bash
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m scripts.kv_reuse --trace /data/tmp/cx-kv-trace.json
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m scripts.kv_reuse --churn --trace /data/tmp/cx-kv-churn.json
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_kv_reuse.py
```

Proving output:

```text
release: growth=1650 B/token window=2703360 B arena=6504960 B/260 blocks
  blocks=315590/315616 records=9899392/9911296 no_cache=14842608 B/step reread=21978 B/step saved=5.489122 us/step
  wired_no_cache=14952960 B/step L2=52428800 B fit=8 arenas
smoke: growth=990 B/token window=540672 B arena=2821632 B/124 blocks
  blocks=67178/67188 records=2438144/2440832 no_cache=2880570 B/step reread=4554 B/step saved=1.065191 us/step
  wired_no_cache=2923008 B/step L2=52428800 B fit=18 arenas
7 passed
```

Additional CPU regression check (same TMPDIR and GPU-disabled environment):

```bash
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_kv_reuse.py tests/mpk/test_plan41.py tests/mpk/test_fixture.py tests/mpk/test_wire.py tests/mpk/test_relaunch_memory.py::test_a_relaunch_resets_the_request_and_never_reallocates tests/mpk/test_single_card.py::test_the_dry_run_passes_with_every_g6_field tests/server/engine/test_mpk_batch_contract.py
```

Result: **54 passed, 1 warning in 27.94s**. The warning is Starlette's existing
AnyIO `BlockingPortal` deprecation. The CPU smoke dry run, one-token batch
contract, fixture mapping, wiring, and repeated-launch reset checks passed.
Ruff and `git diff --check` also passed. Importing the oracle imports neither
torch nor runtime adapters.


## Main snapshot, 2026-10-27 (e8f0e67)

# KV block reuse on the MPK path

CPU audit of `cx-kv`, starting at `5066503`, 2026-10-26. The finding is that the entire
single-request KV working set fits in H200 L2: **6,504,960 B for the 40-layer model,
2,821,632 B for the eight-layer smoke**. Weight streaming can still evict it.
Preserve its device allocations and request ownership; an L2 persistence hint is
plausible, but the bandwidth-only benefit is about **5.49 / 1.07 microseconds per
step**, respectively, under the stable synthetic trace below. This is arithmetic,
not a GPU performance or physical cache-hit measurement.

## Source facts and the two different reuse boundaries

All paths below are relative to the repository root.

| Fact checked in this worktree | Evidence |
|---|---|
| Engine default batch is 1; one token per request per step | `superinfer/engine/mpk.py:37`, `:63-78`; default is not a universal engine batch restriction |
| The wired V4.1 adapter enforces batch 1 | `superinfer/mpk/adapters/mirage/bind.py:56-58` |
| Page size is 64; 2304 positions reserve 36 native token pages | `superinfer/mpk/adapters/mirage/wire.py:51`, `:971-979`; `runtime/persistent_kernel.py:478-491` stores the capacity and page/group size |
| Page metadata is already allocated on the device | `wire.py:914-926`; native queues allocated in `runtime/include/mirage/persistent_kernel/persistent_kernel.cuh:1772-1775` |
| Native pages survive successive device iterations | the same header `:411-436` copies the old page IDs and allocates only the new suffix |
| One offline launch executes prefill and the greedy continuation | `wire.py:852-857`, `:904-911`; `bind.py:115-120` serves subsequent engine steps from that continuation |
| A new launch resets request/page ownership, without reallocating buffers | `wire.py:874-891`; native header `:173-187`, `:1609-1612` |
| No engine block allocator/retention interface exists | `engine/mpk.py:63-78`; `superinfer/mpk/port.py:48-58` has prefill/decode/free but no block snapshot |
| DeepInfer prefix enablement still refuses before loading | `superinfer/engine/deepinfer_adapter.py:619-625` |
| Native Sequence block storage exists, but is not exposed as a Python property | `csrc/engine/sequence.hpp:206`; `csrc/engine/pybind_sequence.cpp:113-137` exposes cache counters/checkpoints, not `block_table` |
| `SequenceMetadata` accepts a block table, but does not expose its allocator-owned table | constructor argument at `pybind_sequence.cpp:139-153`; properties at `:154-168` |

Thus **within-request reuse already exists**. KV is produced on the device; it is
not re-uploaded from the CPU on each engine token. Cross-request prefix retention
is a separate missing ownership/checkpoint facility. The earlier statement about
the inaccessible native block table remains true, with the Metadata-constructor
qualification above. Exposing a vector alone would not make prefix retention safe.

One further qualification matters: the wired indexer scans the **compiled** number
of pages and supplies a **compile-time** `num_valid`, rather than the current
prefix length (`wire.py:524-541`, `runtime/tasks/hopper/v41_index_hopper.cuh:13-21`).
Consequently its current traffic is constant at the 2304-position capacity. Before
the last iteration it can score unwritten future index rows. This audit does not
repair that pinned implementation or certify its output. The valid-prefix reuse
oracle below describes the proposed validity contract; the current wired read
budget is reported separately.

## Recomputed storage, from config and actual sparse plan buffers

Input: `tests/server/models/checkpoints/deepseek_v4_1/config.json`, `text_config`:
40 decoder layers, one shared K=V head, head_dim 512, RoPE width 64 **within** the
512 lanes, window 128, index_topk 512, index head dimension 128. There is no extra
64-lane key and no separate V copy in this sparse format. The stored record is
512 E4M3 bytes plus 512/32 UE8M0 scale bytes = **528 B**
(`builders/v41_attention.py:95-97`, `wire.py:555-593`). Index-K is 128 E4M3 bytes
plus one FP32 scale = **132 B**. Index head count 32 is a query dimension, not
32 separate cached key heads.

The full model has KV/index-K storage owners **2, 8, 14 (C2)** and **20 (C1)**.
Later layers borrow their nearest owner's compressed cache; every layer has its
own window. Additional index-query sources do not allocate more index-K caches.
The smoke takes release layers `(0,1,2,3,20,21,24,25)`, renumbered 0..7
(`builders/fixture.py:42-79`): only one C2 and one C1 storage owner remain.

```
record + index record = 528 + 132 = 660 B/compressed token
smoke growth = (1/2 + 1) * 660 = 990 B/input token
full growth  = (3/2 + 1) * 660 = 1650 B/input token
smoke windows = 8 * 128 * 528 = 540,672 B = 0.540672 decimal MB
full windows  = 40 * 128 * 528 = 2,703,360 B = 2.703360 decimal MB
```

**990 B/token and 0.54 MB match the old report's eight-layer scope, not all 40
release layers.** At 2048 positions, C2 has 16 pages and C1 32. At the plan's 2304
capacity, C2 has 18 and C1 36. A KV page costs 64*528 = **33,792 B**; an index page
(code and scale arrays counted together) costs 64*132 = **8,448 B**.

| Storage | Full 40 layers | Smoke 8 layers |
|---|---:|---:|
| Windows, fixed | 2,703,360 B / 80 KV pages | 540,672 B / 16 KV pages |
| Compressed KV + index-K, at 2048 | 3,379,200 B / 160 pages | 2,027,520 B / 96 pages |
| Total at 2048 | 6,082,560 B / 240 pages | 2,568,192 B / 112 pages |
| Compressed KV + index-K, allocated at 2304 | 3,801,600 B / 180 pages | 2,280,960 B / 108 pages |
| Total allocated at 2304 | **6,504,960 B / 260 pages** | **2,821,632 B / 124 pages** |

Here a source's KV and index pages are distinct; its index code/scale pair counts
as one logical index page, despite being two allocations today. Capacity counts
exclude the tiny compressor state and transient dequantized rows/attention scratch.
Do not use `GraphPlan.kv_cache_bytes` for this calculation: at 2304 it still says
188,743,680 B full / 37,748,736 B smoke, using the generic dense two-BF16-cache
formula (`builders/deepseek_v4_1.py:730-732`). The oracle sizes the emitted sparse
`kv_compress`, `index_k_store`, and `swa_kv_store` buffers instead.

## The reuse map, every layer and every step

Convention: output step `d=0..255` samples from a prefix of **n=2048+d** tokens;
the final forward consumes 2303 tokens and emits token 2304. The plan reserves
2304 positions. An uncounted predecessor at n=2047 supplies the warm state. This
includes the first output at the end of prefill; there are 255 later forwards.
A strictly post-prefill 256-forward convention would instead use n=2049..2304.

For every layer, read the last 128 logical window tokens `[n-128,n)`. They live
in a physical ring, slot `token % 128`: **two physical 64-row pages every step**,
not a growing sequence table. 127 logical records were read in the preceding
step; one is newly written. A logical token-page view would cross three pages
when unaligned, but those are not the two physical window pages used here.

For sparse layers the **synthetic stable-spread** gather is 512 historical
compressed positions `stride*j`, j=0..511: stride=2 for C2, stride=4 for C1. These
are valid throughout the trace and span compressed pages 0..15 / 0..31. The
previous step selected the same 512 rows. This is a reproducible test sequence,
not a measured model top-k. The actual sequence depends on index-query values;
this repository provides no 256-step top-k trace from which to claim a model hit
ratio. For arbitrary top-k, adjacent selected-row overlap can range from zero to
512, even if every page ID overlaps.

Only index-source layers also scan the valid index-K prefix `[0,floor(n/r))`,
where r is the compression ratio. Put `m=floor(n/r)`, `m0=floor((n-1)/r)`,
`p=ceil(m/64)`, `p0=ceil(m0/64)`. That contributes p index pages, p0 previous
pages, m records, m0 previous records and 132*m payload bytes. C2 grows on even n;
C1 grows on every step. Current wired scans instead read all allocated 18/36
pages, including the future suffix.

| Release layers | Compressed KV owner | Top-k owner | Layers also scanning index-K |
|---|---|---|---|
| 0..1 | none | none | none |
| 2..7 | 2, C2 | 2 | 2 |
| 8..13 | 8, C2 | 8 | 8 |
| 14..19 | 14, C2 | 14 | 14 |
| 20..23 | 20, C1 | 20 | 20 |
| 24..27 | 20, C1 | 24 | 24 |
| 28..31 | 20, C1 | 28 | 28 |
| 32..35 | 20, C1 | 32 | 32 |
| 36..39 | 20, C1 | 36 | 36 |

These formulas give the exact numbers for **each** of the 256 steps in each
layer; the test checks all 10,240 full-model layer/step pairs and 2,048 smoke
pairs against the plan. A reproducible JSON dump is available with `--trace` below.

| Layer class | Pages touched / previous pages | Records / previous records | Bytes read with no caching | Bytes absent from previous reads |
|---|---|---|---:|---:|
| Window-only, L0..1 | 2 / 2 | 128 / 127 | 67,584 | 528 |
| C2, no local indexer (15 layers) | 18 / 18 | 640 / 639 | 337,920 | 528 |
| C2, local indexer (L2,8,14) | 18+p / 18+p0 | 640+m / 639+m0 | 337,920+132*m | 528+132*(m-m0) |
| C1, no local indexer (15 layers) | 34 / 34 | 640 / 639 | 337,920 | 528 |
| C1, local indexer (L20,24,28,32,36) | 34+p / 34+p0 | 640+m / 639+m0 | 337,920+132*m | 660 |

The smoke classes are window-only (2), C2 with/without indexer (1 each), and C1
with/without indexer (2 each). Its KV owners are fixture L2,4; its index-query
sources are fixture L2,4,6. Read identity includes cache kind and storage owner;
borrowing layers do not create extra physical allocations.

Full-model totals at **any** step are:

```
records(n) = 40*128 + 38*512 + 3*floor(n/2) + 5*n
no_cache(n) = 12,976,128 + 132*(3*floor(n/2) + 5*n) B
missing(n) = 40*528 + 132*(5 + 3*[n even]) = 21,780 / 22,176 B
pages(n) = 80 + 18*16 + 20*32 + 3*ceil(floor(n/2)/64) + 5*ceil(n/64)
```

For the smoke replace 40,38,3,5 with 8,6,1,2 and 12,976,128 with 2,162,688;
compressed-page accesses are `2*16+4*32`. Its missing payload is 4,488 / 4,620 B.
Sums count each consuming layer's accesses, including repeated accesses to shared
owners; storage capacity counts each owner once. The oracle credits only the
previous step's reads by that same layer, leaving additional within-step sharing
and device writes uncredited.

| Step d / n | Full pages / previous | Full no-cache B | Full missing B | Smoke pages / previous | Smoke no-cache B | Smoke missing B |
|---|---:|---:|---:|---:|---:|---:|
| 0 / 2048 | 1216 / 1216 | 14,733,312 | 22,176 | 256 / 256 | 2,838,528 | 4,620 |
| 1 / 2049 | 1221 / 1216 | 14,733,972 | 21,780 | 258 / 256 | 2,838,792 | 4,488 |
| 2 / 2050 | 1224 / 1221 | 14,735,028 | 22,176 | 259 / 258 | 2,839,188 | 4,620 |
| 65 / 2113 | 1229 / 1224 | 14,788,884 | 21,780 | 261 / 259 | 2,859,912 | 4,488 |
| 129 / 2177 | 1234 / 1229 | 14,843,796 | 21,780 | 263 / 261 | 2,881,032 | 4,488 |
| 130 / 2178 | 1237 / 1234 | 14,844,852 | 22,176 | 264 / 263 | 2,881,428 | 4,620 |
| 193 / 2241 | 1242 / 1237 | 14,898,708 | 21,780 | 266 / 264 | 2,902,152 | 4,488 |
| 255 / 2303 | 1242 / 1242 | 14,951,904 | 21,780 | 266 / 266 | 2,922,612 | 4,488 |

At all other steps every page was touched by its predecessor. New index pages
appear at d=1,65,129,193 (C1) and d=2,130 (C2). SWA pages and the synthetic
compressed gather pages overlap at every step, including those boundaries.

| 256-step, access-weighted result | Full | Smoke |
|---|---:|---:|
| Page hits / page accesses | 315,590 / 315,616 = **99.991762%** | 67,178 / 67,188 = **99.985116%** |
| Record hits / record accesses | 9,899,392 / 9,911,296 = **99.879895%** | 2,438,144 / 2,440,832 = **99.889874%** |
| No-cache payload, mean B/step | **14,842,608** | **2,880,570** |
| Previous-step missing payload, mean B/step | **21,978** | **4,554** |
| Missing payload, total B | 5,626,368 | 1,165,824 |
| Missing payload if first step is cold, total B | 20,337,504 | 3,999,732 |

For the **current wired fixed-capacity index scan**, the no-cache total is
constant **14,952,960 B/step full / 2,923,008 B/step smoke**. It is gather bytes
plus `(3*18+5*36)*64*132` / `(18+2*36)*64*132`. This is independent of which valid
512 rows top-k chooses. All wired index pages overlap across device iterations;
the synthetic gather/window pages also overlap, so that particular page-address
trace would report 100% warm page overlap. It cannot establish valid record hits
in its unwritten suffix.

All byte counts above are **KV/index stored payload**, counting each requested
record once per consuming layer. They are not literal load-instruction bytes,
whole-page transfers, or measured HBM transactions. They omit weights, queries,
top-k logits/IDs, dequantized BF16 rows, scratch, sector rounding, and eviction.
Repeated scale loads can be served by the same cache sectors. Newly produced
rows are conservatively charged as missing even though their device stores can
already populate L2. KV allocation capacity is not per-step bandwidth.

As an adverse test, alternate disjoint gathers `stride*j+(d%2)` from d=1 onward.
The page hit ratios stay **identical**, but record overlap falls to
**49.823071% full / 67.795899% smoke**, with mean missing payload
**10,254,618 / 1,620,234 B/step**. This is a previous-demand oracle: retaining
entire physical pages or more than one prior step could serve additional rows.
It explicitly prevents interpreting a page hit as proof of a record/cache hit.

## H200 L2 arithmetic and the persistence window

Published hardware source: NVIDIA DevTech, *Introduction to CUDA Performance
Optimization*, GTC March 18, 2024, **slide 44, “Memory Hierarchy — NVIDIA H200
SXM”** explicitly lists **50 MiB L2**, or **52,428,800 B**:
[original NVIDIA slides, page 44](https://developer-blogs.nvidia.com/wp-content/uploads/2024/08/CUDA-Programming-and-Optimization.pdf#page=44).
Slide 4 also labels H200 SXM and 50 MB L2. The slide-44 binary unit is used here;
no laptop `nvidia-smi`, CUDA device query, or GPU execution was used.

At the stable trace's peak the distinct hot pages are full: 80 window + 80
compressed + 90 index = **250 pages / 6,167,040 B**; smoke: 16 + 48 + 54 =
**118 pages / 2,618,880 B**. Deduplication is by storage owner, not consuming
layer. Even all reserved pages fit: **260 / 124**, respectively. Their complete
arenas occupy **12.4072% / 5.3818%** of 50 MiB. Capacity division would fit **8
full arenas or 18 smoke arenas**, before competing data. The complete arena is
safer than moving a persistence window to each step's sparse selection and also
covers arbitrary top-k choices at this context length.

A future adapter can allocate one contiguous KV arena with views for each
layer's window and each source's compressed/index arrays, and apply one
`cudaAccessPolicyWindow` to that arena on the **actual persistent-kernel launch
stream**. The native runtime hardcodes split worker/scheduler mode
(`runtime/include/mirage/persistent_kernel/persistent_kernel.cuh:1800`), creates
private streams (`:1936-1940`), and launches data-reading tasks on
`global_runtime_config.worker_stream` (`:1996-2000`). Setting only the Python
current stream window would therefore miss those tasks. A small upstream native
setter must apply the policy to that worker stream; it is not currently exposed
through `PersistentKernel.__call__` (`runtime/persistent_kernel.py:3765-3783`).
The arena base and length cover 6,504,960 / 2,821,632 B of KV, not the
61.8 GB smoke weights or transient rows. Current buffers are separate allocations,
so one stream window cannot select their disjoint ranges. Merely taking their
lowest and highest addresses could accidentally include weights.

Use `cudaGetDeviceProperties` on the eventual H200 to check
`persistingL2CacheMaxSize` and `accessPolicyMaxWindowSize`, then request a set-aside
with `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, arena_bytes)` only if it
fits both limits. Set `hitRatio=1.0`, `hitProp=cudaAccessPropertyPersisting`, and
`missProp=cudaAccessPropertyStreaming` for this small arena. The stream's access
window marks accesses eligible for persistence; **it does not preload, lock, or
guarantee pinning of every cache line**. The 50 MiB total does not prove either
API limit. If unavailable, use normal caching and report that outcome. MIG
disables the set-aside; MPS configures it through the server. Reset the window
when the arena is retired. These semantics and limits are documented in
[NVIDIA CUDA Programming Guide 12.6.3, sections 3.2.3.1–3.2.3.8](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#device-memory-l2-access-management).
The existing pinned runtime has no such policy installed by this change.

Using **2.7 decimal TB/s = 2,700,000 B/microsecond**, the measured bandwidth
supplied by the brief (no independent bandwidth artifact was found here):

```
Full:  no-cache 14,842,608 / 2,700,000 = 5.497262 us/step
       missing     21,978 / 2,700,000 = 0.008140 us/step
       saved  14,820,630 / 2,700,000 = 5.489122 us/step
Smoke: no-cache  2,880,570 / 2,700,000 = 1.066878 us/step
       missing      4,554 / 2,700,000 = 0.001687 us/step
       saved   2,876,016 / 2,700,000 = 1.065191 us/step
```

The current wired payload would cost **5.538133 / 1.082596 us/step** at that rate
if fetched entirely from HBM. One cold arena fill costs **2.409244 / 1.045049 us**
of HBM service, not a copy every step. These are removable HBM-service terms in
an ideal retention scenario, not a measured latency reduction: L2 service still
costs time and can overlap with computation. The multi-GB weight stream, cache
associativity, and the persistence API determine how much is actually retained.
The adverse previous-demand trace saves only **1.699256 / 0.466791 us/step**.

## Smallest block-table interface proposal

Keep `Engine.execute_step(batch)`, its return values, and max_batch_size unchanged.
Add an **optional** capability beside `Runtime` in `superinfer/mpk/port.py`, consumed
by `engine/_mpk_v41.py` and implemented by `adapters/mirage/bind.py`, conceptually:

```python
retain_blocks(slot, *, request_epoch, cached_tokens, blocks: Sequence[BlockRef]) -> None
# BlockRef = (kind, source_layer, logical_page, physical_page, generation, valid_rows)
```

The engine identifies the request/slot and last committed cached-token prefix;
the adapter owns tensor storage, source mapping, page generations and bounds.
The same table must drive every reader/writer, not just an L2 hint. Use immutable
snapshots from an adapter-owned allocation table, never caller-provided raw GPU
pointers. Validate the whole snapshot before changing state; invalid epochs,
source/ratio mismatches, missing prefix pages, recycled physical pages, or a
cached length beyond committed rows must reject without mutating the active
request. `free(slot)` invalidates its epoch; pin references until its in-flight
launch completes. The cache identity includes model/weights, dtype/layout, RoPE
configuration and token prefix. A different request defaults to a cold snapshot.
Full immutable pages may be retained; partial compressed tails need valid-row
counts, while window-ring overwrites need token ranges/generations. C2 compressor
state and the rolling window require matching checkpoints; valid pages alone
cannot resume the model.

For today's MPK **the minimal usable version is same-allocation, same-request,
identity mapping**: the adapter preserves existing arrays and, with the native
worker-stream hook described above, attaches the arena policy once per offline
launch. The host cannot send a retention call for every
device iteration: prefill plus decode is one launch. The native allocator already
preserves old pages internally. Cross-request retention/remapping needs a later
upstream runtime change: seed ownership/lengths without `init_request_resources`
resetting them and make the sparse kernels consume the table. Their current
gather/compressor/index-store address arithmetic is linear in logical slots
(`runtime/tasks/hopper/v41_kv_gather_hopper.cuh:15-25,64-69`,
`v41_index_k_store_hopper.cuh:56-73`, `v41_kv_compress_hopper.cuh:69-72`), so exposing
native `paged_kv_indices` alone would not enable arbitrary physical remapping.
Dynamic valid-prefix index bounds must also replace the frozen `num_valid`.
These changes are **proposed, not implemented**; pinned runtime files are untouched.

An optional capability preserves CPU/other adapters and the frozen public engine
seam. Making it mandatory on `Runtime`, adding a required `execute_step` argument,
or calling it as though the offline launch were a host-controlled token loop
would break the current seam/smoke path.

The single-card smoke does 100 warmup and 3 measured requests. Its existing
request reset must remain the default. Blindly trusting retained physical IDs
would let a new request reuse old window rows; skipping a C2 write would lose its
two-token pooling state; reusing a generic 36-page token table for compressed
storage would confuse C2's 18 pages and C1's 36. Those errors can change the first
32 output IDs, determinism, and output length checks. Keeping a prefix without
restoring history, step, valid lengths, and checkpoints similarly breaks resume.
Allocating a replacement KV arena every request would reintroduce memory growth;
allocate once and use views instead. A persistence hint itself must not alter
tokens. No GPU smoke pass is claimed here.

## CPU proof and reproduction

`scripts/kv_reuse.py` implements only the arithmetic oracle.
`tests/mpk/test_kv_reuse.py` runs its CLI as a black box on both config scopes,
loads every layer/step from JSON, and independently checks the counts against
actual sparse plan shapes. It also tests disjoint gathers, ring overwrite,
request reset, storage-owner separation, capacity, cold start, and bandwidth
arithmetic. The synthetic test asserts the proposal, not device L2 behavior.

Every shell command begins with the required TMPDIR export. Use the existing
project environment; no installs, GPU use or rental:

```bash
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m scripts.kv_reuse --trace /data/tmp/cx-kv-trace.json
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m scripts.kv_reuse --churn --trace /data/tmp/cx-kv-churn.json
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_kv_reuse.py
```

Proving output:

```text
release: growth=1650 B/token window=2703360 B arena=6504960 B/260 blocks
  blocks=315590/315616 records=9899392/9911296 no_cache=14842608 B/step reread=21978 B/step saved=5.489122 us/step
  wired_no_cache=14952960 B/step L2=52428800 B fit=8 arenas
smoke: growth=990 B/token window=540672 B arena=2821632 B/124 blocks
  blocks=67178/67188 records=2438144/2440832 no_cache=2880570 B/step reread=4554 B/step saved=1.065191 us/step
  wired_no_cache=2923008 B/step L2=52428800 B fit=18 arenas
7 passed
```

Additional CPU regression check (same TMPDIR and GPU-disabled environment):

```bash
export TMPDIR=/data/tmp; CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 /home/ckl/projects/superinfer/.venv/bin/python -m pytest -q tests/mpk/test_kv_reuse.py tests/mpk/test_plan41.py tests/mpk/test_fixture.py tests/mpk/test_wire.py tests/mpk/test_relaunch_memory.py::test_a_relaunch_resets_the_request_and_never_reallocates tests/mpk/test_single_card.py::test_the_dry_run_passes_with_every_g6_field tests/server/engine/test_mpk_batch_contract.py
```

Result: **54 passed, 1 warning in 27.94s**. The warning is Starlette's existing
AnyIO `BlockingPortal` deprecation. The CPU smoke dry run, one-token batch
contract, fixture mapping, wiring, and repeated-launch reset checks passed.
Ruff and `git diff --check` also passed. Importing the oracle imports neither
torch nor runtime adapters.
