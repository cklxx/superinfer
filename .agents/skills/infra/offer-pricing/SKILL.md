---
name: offer-pricing
description: "Use before naming a GPU rental price or card count in chat. Decides which offer to buy and what the bill will be."
version: 1.0.0
---

# Look at `dph_total` grouped by `num_gpus` from the raw offer list: per-card extrapolation was off by 10x — $4.28/h for 1xH200 against $42.94/h for 8x ← MEASURED

Multi-GPU offers are a scarcer pool than the single card → extrapolation is not a price.
8xH200 at **$42.94/h** against the ~**$27** that a $4.28 single card implies ← MEASURED.
`num_gpus=1` as a query filter → `[]` while the same card has five offers ← MEASURED(H200, all bundles); filter `num_gpus` client-side from the raw JSON.
`gpu_name=H200 NVL` → q-syntax parse error, and the %20-encoded form returns 0 rows ← MEASURED; ask by shape (`num_gpus`, `compute_cap`), not by variant.

```sh
vastai search offers 'gpu_name=H200 rentable=true' -o dph_total --raw   # then group by num_gpus in python
```

## Trap

The per-card multiplication looks like arithmetic → $4.28 x 8 = $34.24, but the 8x offer is $42.94/h ← MEASURED.
"No supply" from a filtered query → the filter returned `[]`, not the inventory ← MEASURED.
A card named `sm120` answers an H200-shaped search → an SM90 kernel dies after the boot is paid for ← MEASURED.

## Boundary

Quote nothing until `num_gpus` and `compute_cap` are read out of the raw JSON.
`dph_total x planned minutes > credit` → change the shape, not the cap: 8xH200 at $45–49/h exhausts $82 in ~**1.7 h** ← MODEL, and ~$15 credit rules out 4xH200 ($17–21/h) ← MEASURED(2026-11-07).
Exact card missing → H100 SXM at ~$2.13/h (`compute_cap 900`) proves the code path; an H200 tok/s does not come from it ← MEASURED, EXTERNAL(vendor spec: 3.35 vs 4.8 TB/s).

## Depth

substitute boxes when the shape is missing, and sizing a rental against the credit: `references/which-box-when-the-shape-is-missing.md`
cross-vendor listings and the per-card comparison: `references/cross-vendor-price-per-card.md`
