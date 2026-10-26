# G0: the V4.1-Flash storage map, measured

Gate G0 of `docs/checklist-w4a8-mpk.md`. Source: the 48 shard headers of `deepseek-ai/DeepSeek-V4.1-Flash-1017`
@ `1bae0e1088993b9b82de08f59de5be5a34e42170`, read with HTTP range requests. The first request fetches the 8-byte
length and the second fetches the JSON header. No tensor payload was downloaded: about 10 MB came over the wire in 2 minutes.

```
python -I scripts/v41-shard-headers.py --cache /tmp/v41-headers > docs/reports/artifacts/v41-storage-map.tsv
```

`docs/reports/artifacts/v41-storage-map.tsv` is the full table, with 370 groups. Its columns are tensor group (layer folded to
`{L}`, expert to `{e}`), dtype, shape, scale sibling, count and bytes. Bytes come from each tensor's `data_offsets`,
and the script checks every tensor's byte count against `shape × itemsize`. It also checks that the headers name exactly the
index's 96,085 tensors.

## The total

```
# dtype I8       278585671680  278.59 GB  259.45 GiB  54.6%
# dtype F8_E4M3  204015223296  204.02 GB  190.00 GiB  40.0%
# dtype F8_E8M0   23563015184   23.56 GB   21.94 GiB   4.6%
# dtype BF16       3952883712    3.95 GB    3.68 GiB   0.8%
# dtype F32         169229128    0.17 GB    0.16 GiB   0.0%
# tensors 96085  total 510286023000 = 510.29 GB = 475.24 GiB  index total_size 510286023000  diff 0
```

The "475 GB" in the briefs is **475.24 GiB**. The same bytes are 510.29 GB in decimal units. The table reproduces the index
total to the byte, so the error is 0%, inside the 1% bound. The checkpoint has 48 shards, not 90, and it is FP8/FP4, not bf16.

## By role

| group | dtype on disk | scale sibling | GiB |
|---|---|---|---:|
| routed experts, 40 layers × 384, `w1 w3 [2304, 2560]`, `w2 [5120, 1152]` | `I8` = 2 × FP4 E2M1 per byte | `F8_E8M0`, one per 32 values of a row (`[2304,160]`, `[5120,72]`) | 253.12 + 15.82 |
| **Engram n-gram tables**, layers 1 and 14, `[384006168, 256]` and `[384016682, 256]` | `F8_E4M3` | `F8_E8M0` `[rows, 8]`: **1×32** blocks, not 32×32 | 183.11 + 5.72 |
| MTP routed experts, 3 layers × 128 (`dspark_n_routed_experts`), same shapes | `I8` (MXFP4) | `F8_E8M0` per 32 | 6.33 + 0.40 |
| attention `wq_a wq_b wkv wo_a wo_b`, indexer `wq_b`, 43 layers | `F8_E4M3` | `F8_E8M0`, 32×32 blocks | 5.11 |
| attention BF16 parts: compressor, indexer `wk`/`weights_proj`, norms | `BF16` | — | 0.04 |
| embed + head, `[129280, 5120]` each | `BF16` | — | 2.47 |
| shared experts (43 layers) + `mtp.0.main_proj [5120, 15360]` | `F8_E4M3` | `F8_E8M0`, 32×32 | 1.49 |
| vision tower + aligner (256 block tensors, patch embed, norms) | `BF16` | — | 0.90 |
| Engram `wkv [25600, 6144]`, `q_weight`, `k_weight` | `F8_E4M3` / `BF16` | `F8_E8M0`, 32×32 | 0.29 |
| norms, `ffn.gate.weight`, rest | `BF16` | — | 0.27 |
| `hc_*`, `gate.bias`, `gate.bias_vl`, `attn_sink` | `F32` | — | 0.16 |
| **total** | | | **475.24** |

## Findings that change the plan

1. **Experts are MXFP4 on disk, not MXFP8.** Every routed-expert weight (main and MTP, 47,232 tensors) is `I8`
   with a per-32 `E8M0` scale. No routed expert is `F8_E4M3`. The W4A8 plan stands as written: the weights stay 4-bit, and G1 is
   a repack into our layout, not a requantization. Dense weights are already FP8 with 32×32 E8M0 blocks.
2. **Engram tables are 38.6% of the checkpoint (188.83 GiB with scales), and nothing in the plan accounts for them.** `_UNMODELED` in
   `superinfer/mpk/builders/deepseek_v4_1.py` says the lookups are not emitted. `superinfer/server/dryrun.py` keeps
   the tables in host storage unless `engram_on_gpu` is set. The tables are gather-only, so their natural home is host memory.
   Their scales are 1×32 per row, a different block shape from the 32×32 dense blocks, and G1's manifest must name that
   rule separately.
3. **The GPU-resident set is 285.51 GiB**: 475.24 minus the Engram tables (188.83) minus the vision tower (0.90).
   The 40 main layers' routed experts are 268.94 GiB of that, **6.72 GiB per layer**. One H200 (143,771 MiB = 140.4 GiB as nvidia-smi reports it) cannot
   hold the full model in W4A8. The single-card smoke therefore runs a documented layer subset, which is the G3 route the checklist
   already allows, and G3 must pick a layer count that fits 140.4 GiB with KV and the megakernel's buffers.
4. **`attn.indexer.wq_b` is `F8_E4M3`.** This was already known from `wcheck`'s `tensors.tsv`, and this measurement confirms it.
   The plan's FP8 path (G2/G4) must include it.

Correction (task 1): the first version of the role table above matched `norm` and `attn` before `vision`, which put
0.25 GiB of vision-tower tensors under attention. With vision matched first, vision is 0.904 GiB, which is exactly the
bytes of the 266 tensors `tensors.tsv` leaves out. Attention BF16 is 0.04 GiB, and the GPU-resident set is 285.51 GiB, not 285.76.
The total is unchanged.
