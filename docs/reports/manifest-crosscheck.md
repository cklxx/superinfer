# Independent manifest crosscheck

MANIFEST-CHECK: FAIL rank-manifest generation and its reader are absent from this checkout

Audited branch `codex-crosscheck`, base commit `4f6ecce122c0ddec84875aa119980568d2956f9b`.
CPU only; no GPU queries, device execution, checkpoint payload downloads, or installs.
This is a failure to establish the requested equivalence, not an observed manifest byte corruption.

## Implementation available for examination

Read `rank_slice`, `split_axis`, and `rank_tensor` in
`superinfer/mpk/builders/tp_shard.py`, `fetch` and `ranges` in
`scripts/bench_eight_w4a8.py`, and `superinfer/engine/_safetensors.py`.
`fetch` still creates a separate sparse safetensors file per rank and writes each
selected range into it. Its `completed.jsonl` is a download journal, not a manifest
consumed by an on-demand reader. `_safetensors.load_checkpoint` mmaps those files
and passes full original tensor views to consumers. There is no rank-manifest
producer or reader to call here. The existing `w4a8-manifest.json` belongs to the
checkpoint quantization converter and does not implement this proposal.

Consequently, **every rank's manifest-to-reader comparison remains open**. No
manifest mismatch tensor or byte offset can honestly be supplied for absent code.
Do not interpret the passing baseline tests below as manifest acceptance.

## Independently constructed byte oracle

Added `tests/mpk/test_manifest_crosscheck.py`. It writes its own two-layer,
four-expert checkpoint, with 45 named tensors distributed across two shards.
Values depend on both tensor identity and element position, so wrong offsets and
strides are visible. BF16 values are raw uint16 bits, F32 values use float32
storage, and packed-like codes/scales use U8. No fixture generator, `rank_tensor`,
or production `ranges` routine computes the expected bytes.

For ranks 0–7 it calls `rank_slice` directly, obtains expected C-order bytes by
plain NumPy slicing, then compares those bytes with the selected portions of the
actual files written by `fetch`. A second independent oracle slices an array of
byte positions, coalesces adjacent positions, and compares the complete expected
`(file, absolute start, absolute end)` set against the download journal. This
also checks absence of transfers for tensors a rank does not hold, rather than
merely checking present tensors.

Coverage includes row cuts (`wq_b`, `wo_a`, shared w1/w3 scales, head, Engram),
strided column cuts (`wo_b`, shared w2), replicated embedding and norms, optional
`model.` prefixes, whole-expert selection, uneven dimensions (19), zero-length
sink cuts (three elements over eight ranks), and excluded MTP. With four experts
over eight ranks the exact expert owners are ranks 1, 3, 5, 7; the other ranks
receive `None`. Experts are separately named tensors, so the current code does
not slice an expert axis inside an aggregated tensor.

The second fixture uses a sparse padding tensor to put selected payloads beyond
`2**31 + 123` in one shard. It performs real seeks and reads without allocating
2 GiB of padding. Both variants have many tensors with nonzero tensor offsets.
Each variant checks **184 selected tensor/rank pairs**, including **10 empty
slices**, and **176 omitted tensor/rank pairs** (other ranks' experts and MTP).
Across both variants there are **zero byte or interval mismatches** in the copy
baseline. Initial fixture debugging used an unsupported layer-0 Engram name;
the fixture now uses the release-supported layer 1, respecting fetch's allowlist.

## Offset and shard-boundary evidence

`scripts/manifest-crosscheck-metadata.py` audits preexisting cached release
metadata at `/tmp/v41-headers`. Its machine-readable output, including SHA256
digests of all 49 input files, is
`docs/reports/artifacts/manifest-crosscheck-metadata.json`.
These cached files were not independently authenticated against the remote
pinned revision; payload contents were not available or validated.

The cached index and all 48 shard headers agree on **96,085 tensors** and
**510,286,023,000 payload bytes**, matching `metadata.total_size`. Every indexed
name appears in exactly one header in exactly its indexed shard. Within every
shard, sorted `data_offsets` tile `[0, payload_bytes)` without gaps or overlaps;
every tensor's byte extent equals its shape product times stored dtype width.
Thus **no tensor is split across shards in this cached release metadata**.
An index `weight_map` alone has no offsets and would not prove this; this result
uses the per-shard headers as well. Remote provenance remains open.

Offsets are relative to each shard's payload start, and each tensor has its own
interval in that payload. The absolute byte formula is
`8 + header_length + tensor.data_offsets[0] + slice_relative_offset`.
Reusing another tensor's start, omitting the header prefix, or applying the start
twice fails the oracle. A column slice generally needs one interval per row;
a single contiguous span would include other ranks' columns.

The two large shards have the following exact payload extents:

| Shard | Tensor | Relative byte interval |
| --- | --- | --- |
| 00047 | `layers.1.engram.embed.weight` | `[0, 98305579008)` |
| 00047 | `layers.1.engram.embed.scale` | `[98305579008, 101377628352)` |
| 00047 | `layers.1.engram.wkv.scale` | `[101534996672, 101535150272)` |
| 00048 | `layers.14.engram.embed.weight` | `[0, 98308270592)` |
| 00048 | `layers.14.engram.embed.scale` | `[98308270592, 101380404048)` |
| 00048 | `layers.14.engram.wkv.scale` | `[101537772368, 101537925968)` |

Each contains six tensors. The largest payload ends are **101,535,150,272** and
**101,537,925,968**, respectively. Both starts and lengths must avoid 32-bit
truncation. The copy baseline passes the synthetic >2³¹ test; representation,
serialization, and seeking in the proposed manifest reader remain open.
`weights.release_index()` is explicitly a notional one-shard layout generated
from tensor shapes; its synthetic offsets are not evidence about release shards.

## MTP discrepancy in the brief

The cached release headers contain **2,401 MTP tensors totaling 7,932,874,632
bytes**. The current `v41-ownership-w8.tsv` has 115 folded MTP rows with that same
byte total, and **all 115 have owners**. Its ownership model differs from the
serving layout. The statement that this TSV assigns those bytes to nobody is
false in this checkout; `ownership.py` also explicitly documents their ownership.

Serving `fetch` skips every name whose normalized name starts with `mtp.`.
`rank_bytes` also excludes bare `mtp.*`. However, `rank_slice` itself does **not**
exclude MTP: for example, `mtp.0.norm.weight` of shape `(8,)` returns `[0:8]` on
every rank, as does its `model.`-prefixed spelling. A manifest built only by
enumerating `rank_slice != None` would therefore differ from the copy route.
The test verifies the existing fetch excludes the synthetic MTP tensor on all
eight ranks. Whether the proposed route preserves this exclusion is open.

## Validation and remaining acceptance

Commands run locally with the existing `.venv`, no installs:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -s tests/mpk/test_manifest_crosscheck.py
.venv/bin/python scripts/manifest-crosscheck-metadata.py /tmp/v41-headers > docs/reports/artifacts/manifest-crosscheck-metadata.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/mpk/test_tp_shard.py tests/mpk/test_bench_eight.py
```

Independent oracle: **3 passed in 6.24s**, exit 0. Metadata audit: exit 0,
zero errors or missing tensors. Existing sharding/fetch regression suite:
**18 passed in 50.63s**, exit 0. `git diff --check` also passed.

To close acceptance, the actual manifest producer and reader must be made
available and run against this same independent NumPy oracle, including exact
tensor-set equality, omitted MTP/experts, empty cuts, strided columns, and large
absolute offsets. No device is needed for those checks. Actual remote checkpoint
payload equivalence and authenticity remain open without the real data; device
correctness and performance have not been tested.
