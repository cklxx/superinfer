---
name: offer-pricing
description: "Use before naming a GPU rental price or card count in chat. Decides which offer to buy and what the bill will be."
version: 1.0.0
---

# The price comes from the offer list, never from a per-card estimate

per-card extrapolation → wrong, because multi-GPU offers are a scarcer pool
8xH200 listed at **$42.94/h** against the 1xH200 it was extrapolated from at **$4.28/h** ← MEASURED(one day's offer list) — 10x, not 8x
8xH200 on one host at **$42.94/h** against the ~$27 a four-dollar single card produces ← MEASURED
`num_gpus=1` as a query filter → returns `[]` while the same card has five offers ← MEASURED(H200, all bundles)
filter `num_gpus` client-side from the raw JSON → "no supply" stops being a wrong answer the owner acts on

```sh
vastai search offers 'gpu_name=H200 rentable=true' -o dph_total --raw   # then group by num_gpus in python
```

`gpu_name=H200 NVL` → q-syntax parse error, and the %20-encoded form returns 0 rows ← MEASURED
ask by shape, not by variant ? read `num_gpus` and `compute_cap` out of the JSON : quote nothing

## Depth

substitute boxes when the shape is missing, and sizing a rental against the credit:
`references/which-box-when-the-shape-is-missing.md`
cross-vendor listings and the per-card comparison: `references/cross-vendor-price-per-card.md`
