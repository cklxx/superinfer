# Engram, host-resident: wire the four ops without NVSHMEM

kailun's decision: integrate Engram now, and keep the tables in **host memory** rather than in HBM. Your job is to turn
that into a plan and a patch. Work on branch `o55-engram` off current main. CPU only.

## The constraint that makes host memory the right answer

```
per-card weights, world 8:            36.32 GiB        budget 111.62 GiB
Engram tables, world 8:              366.22 GiB total = 45.78 GiB per rank
resident beside the weights:          82.09 GiB        headroom 29.52 GiB
```

45.78 GiB does not fit in a 29.52 GiB headroom, so the tables stay in pinned host memory and the device reads rows
zero-copy (`cudaHostAllocMapped`). Traffic is small: 6 n-grams × 256 × 2 B ≈ **3 KB per token per Engram layer**, which
PCIe serves in microseconds. This removes the `engram_nvshmem_get` requirement entirely.

## What already exists (do not rebuild it)

- `superinfer/mpk/builders/engram.py:16` — the four ops and their input/output/weight contract: `engram_hash`,
  `engram_gather`, `engram_projection`, `engram_gate`.
- `engram.py:35` — the refusal text that fires today, because no wired producer/consumer exists.
- `superinfer/mpk/builders/engram_subset.py` — subset declaration, table sizing, per-rank budget, consumer check.
- `deepseek_v4_1.py:214-216` — `engram_layer_ids`, `dropped_engram_layers`, `dropped_engram_tables`.
- `wire.py:299` — strips the unmodelled entry once the subset is declared.

## What to produce

1. **A design note** `docs/reports/engram-host-resident.md`: the four ops mapped onto this design, where each runs
   (host python, device kernel, or the existing glue), the pinned buffer layout, and the explicit **host→device
   dependency edge** that makes the gather ordered inside the static graph. State what the graph looks like for one
   Engram layer, in the same vocabulary as `docs/reports/parallel-strategy.md`.
2. **The wiring**: `wire.py` gains the four kernels for SM90 (or a documented subset if a kernel must wait), and
   `engram.py`'s refusal must stop firing for a config that declares Engram layers once the wiring exists. The refusal
   stays for the cases that are still unwired — name them in the note.
3. **The table loader**: a function that maps `engram.embed.weight` tables from host pinned memory, sized from
   `engram_num_embeddings × engram_head_dim`, one per Engram layer, with the per-rank byte accounting printed.
4. **Tests** in `tests/mpk/test_engram_host_resident.py`: black-box. A tiny config with two Engram layers must plan
   without a refusal, the plan must name the four ops, and the per-rank table bytes must match the arithmetic above.
   A config that declares Engram but has no hash producer must still be refused.
5. **The honest limit**: if a device kernel cannot be written and validated without a GPU (there is credit, but no boot
   has been sanctioned yet), write the kernel contract and the CPU-side path, mark the device path `UNTESTED`, and say
   exactly which measurement proves it.

## Constraints

- `export TMPDIR=/data/tmp`. Do not call `vastai`; the Vast account is a **shared team account** (`JS Team`), other
  people's instances appear in the list, and destroying one is not ours to do.
- `python -m pytest tests -q` stays green.
- No interface changes outside the Engram path; the REPORT schema and the verdict lines stay as they are.
