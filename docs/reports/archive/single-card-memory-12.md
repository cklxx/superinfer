# Task 12: fixed one-card smoke memory ledger, without a card

The current source requests **62,192,208,470 bytes (62.192208470 GB)** for the
fixture, before unmeasured CUDA/allocator overhead, against **119,850,000,000
bytes (119.85 GB)**. This is an allocation ledger, not a measured H200 peak.
An exact peak including CUDA context and allocator state cannot be obtained
from a CPU command or reconstructed from the available rounded peak alone.

Command executed in the repository `.venv`:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/single-card-memory.py \
  --out docs/reports/artifacts/single-card-memory
```

The command uses `single_card.PROTOCOL` directly: batch 1, input 2048, output
256, greedy, 100 warmups and 3 repetitions. `fixture.fixture_index()` and
`weights.fused_layout()` supply the weight sizes. The unmodified default fixture
has release layers 0, 1, 2, 3, 20, 21, 24, 25, 384 experts per layer, hidden size
5120, 64 attention heads, head dimension 512, and a sliding window of 128.
There are 2304 positions and 36 pages of 64 positions.

Actual CPU tensors with the fuse buffers' byte sizes carry the packed shapes
and strides through the production registrars and native emitter; their
uninitialized weight values are never used to execute inference. No CUDA API
is replaced or mocked. The kernel target is explicitly SM90. H200's 132 SMs
select 128 workers and 16 schedulers by the runtime's scheduling rule. No
kernel is compiled or launched; a small host program compiles the real runtime
header to query its ABI sizes. CUDA remained uninitialized.

All GB below are decimal. The individual rows are disjoint requested storage;
tensor views and old/new names for the same metadata buffer are counted once.

| Component | Bytes | GB |
|---|---:|---:|
| Weights: FP4 expert codes | 54,358,179,840 | 54.358179840 |
| Weights: FP8 codes | 1,311,768,576 | 1.311768576 |
| Weights: fused UE8M0 scale grids | 3,398,667,264 | 3.398667264 |
| Weights: BF16 fuse slots | 2,696,290,816 | 2.696290816 |
| Weights: F32 fuse slots | 14,336 | 0.000014336 |
| Weights: expanded FP8 row scales, source grids retained | 40,992,768 | 0.040992768 |
| KV: sliding windows | 540,672 | 0.000540672 |
| KV: compressed records | 1,824,768 | 0.001824768 |
| KV: index codes and scales | 456,192 | 0.000456192 |
| Workspace: activations and scratch | 16,406,570 | 0.016406570 |
| Workspace: gate/up shuffle copies | 194,641,920 | 0.194641920 |
| RoPE: computed F32 tables | 13,565,952 | 0.013565952 |
| Metadata: tokens, steps, page indices | 18,768 | 0.000018768 |
| Runtime: task table | 6,862,464 | 0.006862464 |
| Runtime: events and counters | 13,464 | 0.000013464 |
| Runtime: worker/scheduler queues and pointers | 17,338,776 | 0.017338776 |
| Runtime: request/page queues and first tasks | 172 | 0.000000172 |
| Runtime: TMA descriptors | 407,424 | 0.000407424 |
| Runtime: requested CUDA printf FIFO | 134,217,728 | 0.134217728 |
| **Static requested subtotal** | **62,192,208,470** | **62.192208470** |
| CUDA context, loaded modules and other driver state | unmeasured | unmeasured |
| Allocator reserve, fragmentation and allocation rounding | unmeasured | unmeasured |
| **Complete peak** | **62,192,208,470 + unknown** | **62.192208470 + unknown** |
| **Budget** | **119,850,000,000** | **119.850000000** |
| **Headroom for unmeasured terms** | **57,657,791,530** | **57.657791530** |

The largest reducible resident term is FP4 expert codes (54.358179840 GB);
the smallest protocol change required by the static ledger is **none**, while
a guaranteed fitting protocol cannot be named without measuring the unknown
context and allocator terms.

The native graph contains 196 plan ops, 17,871 tasks, 374 events, one first
task, and 3,183 TMA descriptors. The host ABI command returned `TaskDesc=384`,
`EventDesc=24`, `TaskId=8`, `EventId=8`, `EventCounter=8`, `pointer=8`, `int=4`,
and `CUtensorMap=128` bytes. These replace the older report's approximate
task-size allowance. The printf row is the source's requested limit; driver
rounding or additional context allocations remain in the unmeasured terms.

The loader has 18,637 source slots in 204 fused part buffers, totaling
61,764,920,832 bytes. It keeps each buffer once; names in `loader.tensors` and
fused plan weights are views. Expanded FP8 scales add 40,992,768 live bytes.
The source grids remain referenced, so live weight storage is 61,805,913,600
bytes. `device_weight_bytes()` returns 61,804,632,576 bytes: it subtracts the
1,281,024 bytes of source FP8 grids when adding their replacement. This audit
counts both. It does not change the budget helper or production behavior.

The emitted 244 `cudaMalloc` requests total 213,870,122 bytes: 2,821,632 KV
bytes plus 211,048,490 workspace bytes. The dense fallback's
`plan.kv_cache_bytes=37,748,736` is not the sparse fixture's wired allocation.
The actual sparse allocations, including source reuse and page padding, are
the KV rows above. Compressor state is included in workspace scratch.

The reported old peak, 133.9 GB, exceeds the budget by 14.05 GB. Its earlier
128 GB reading already exceeds the budget; stopping before launch 6 alone
would not fit. The old report identifies per-tensor uploads followed by
fusion, cached uploads invisible to raw `cudaMalloc`, and repeated init
allocations. Current `FusedLoader.load()` copies directly into the final
buffers, and `WiredKernel.generate()` uses `init_request_func()` after the
first launch. Thus the old peak must not be assigned to this current ledger.
Even two copies of today's fuse buffers alone would exceed the budget by
3,679,841,664 bytes, independent of prompt length. This is a source arithmetic
comparison, not a measurement of the old allocator's cache.

The available evidence does not contain the H200 allocator snapshots,
context/module memory measurements, or per-allocation history needed to
reconcile every physical byte of the old 133.9 GB. In particular, the earlier
report's context allowance, extrapolated smaller-card totals, and conjectured
per-allocation rounding are not measurements for this protocol. They are not
used in this table. Full measured-peak acceptance remains unverified under
the no-card constraint.

Evidence is in [summary.json](../artifacts/single-card-memory/summary.json),
[fuse-buffers.tsv](../artifacts/single-card-memory/fuse-buffers.tsv), and
[native-allocations.tsv](../artifacts/single-card-memory/native-allocations.tsv).
The summary records input config, protocol, source hashes, native source hash,
ABI sizes, counts, versions, and unknown physical-memory fields as `null`.
Independent sums of both TSV files matched the summary. Ruff and
`git diff --check` passed. No PROTOCOL constants, production code or tests were
changed, and no GPU, network install or mock was used.
