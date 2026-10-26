# Replicated (8,8,8) collectives audit

Audited 2026-10-26. **The shard has exactly 81 allreduce collectives per decode token:
40 attention + 40 MoE + 1 head argmax. The requested union of `ALLREDUCE_OPS` and
`ARGMAX_SLOT_OPS` contains 83 ops**, because `argmax_pack` and `argmax_unpack` are local
slot conversion ops. Collective discrepancy from 81: **0; no missing or extra collectives**.
Union discrepancy from 81: **+2**, precisely those two local ops.

## Scope and source revisions

The enumerated code is the `cx-ranks` pre-audit commit,
`3e1acef5c3d5c08d077a39958ad7395ae6a84a6c`. Input is the release config at
`tests/server/models/checkpoints/deepseek_v4_1/config.json`; batch 1, sequence length 2048,
max-new 256, BF16 activations, default release weight format, no MTP, one local argmax task.
`tp_shards(..., world=8, config=cfg)` constructs all eight TP8/EP8 ranks. Routing, the shared
KV path, and norms are replicated. No model weights or GPU execution are needed for this audit.

The requested `docs/reports/alpha-measured-8xh200.md` is absent from this checkout, and its
`docs/reports/8card-design.md` still gives the old 1.520 ms / 2.101 ms predictions at alpha
3 / 10 us. The alpha report and revised design were read from the local Git object database, pinned to **`9e103aed4874155a9fa362c99cb0c2db4253c989`**. That design's section 3.1
and revised verdict recommend the replicated 81-collective layout at **4.081 ms/token**,
or **4.150 ms/token** with two Engram gathers. The builder/config diff against that revision
contains only an explanatory docstring addition in `tp_shard.py`; executable builder code
and the release config agree. Both design revisions are compared below to avoid treating
this checkout's older estimate as the current recommendation.

## Count and complete enumeration

| Class | Placement | Count | Network collectives |
|---|---|---:|---:|
| `allreduce` | after `o_proj`, layers 0–39 | 40 | 40 |
| `allreduce` | after `moe_combine`, layers 0–39 | 40 | 40 |
| `argmax_pack` | head, after `argmax_partial` | 1 | 0 |
| `argmax_allreduce` | head, after `argmax_pack` | 1 | 1 |
| `argmax_unpack` | head, after `argmax_allreduce` | 1 | 0 |
| **Total selected** | | **83** | **81** |

The assertions compare the actual per-layer allreduce placements against the full expected
set, check both slot ops, and verify identical op indices/names/layers/stages on all ranks.
Thus this table enumerates rank 0 and applies unchanged to ranks 1–7. Layer and shard op
indices are zero-based; entry numbers are one-based. Each rank has 901 original ops +
81 allreduces + 2 local slot ops = 984 ops. Eight rank participants in the same collective
do not multiply per-token latency by eight.

```text
rank 0: allreduce=80, argmax_allreduce=1, argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984
rank 1: allreduce=80, argmax_allreduce=1, argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984
rank 2: allreduce=80, argmax_allreduce=1, argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984
rank 3: allreduce=80, argmax_allreduce=1, argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984
rank 4: allreduce=80, argmax_allreduce=1, argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984
rank 5: allreduce=80, argmax_allreduce=1, argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984
rank 6: allreduce=80, argmax_allreduce=1, argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984
rank 7: allreduce=80, argmax_allreduce=1, argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984
collectives_per_token 81
collectives_equal_81 True
count_delta_from_81 0
```

| Entry | Shard op index | Layer | Stage | Op name | Immediately after | Collective? |
|---:|---:|---|---|---|---|---|
| 1 | 12 | 0 | attn | `allreduce` | `o_proj` | yes |
| 2 | 23 | 0 | moe | `allreduce` | `moe_combine` | yes |
| 3 | 35 | 1 | attn | `allreduce` | `o_proj` | yes |
| 4 | 46 | 1 | moe | `allreduce` | `moe_combine` | yes |
| 5 | 67 | 2 | attn | `allreduce` | `o_proj` | yes |
| 6 | 78 | 2 | moe | `allreduce` | `moe_combine` | yes |
| 7 | 90 | 3 | attn | `allreduce` | `o_proj` | yes |
| 8 | 101 | 3 | moe | `allreduce` | `moe_combine` | yes |
| 9 | 113 | 4 | attn | `allreduce` | `o_proj` | yes |
| 10 | 124 | 4 | moe | `allreduce` | `moe_combine` | yes |
| 11 | 136 | 5 | attn | `allreduce` | `o_proj` | yes |
| 12 | 147 | 5 | moe | `allreduce` | `moe_combine` | yes |
| 13 | 159 | 6 | attn | `allreduce` | `o_proj` | yes |
| 14 | 170 | 6 | moe | `allreduce` | `moe_combine` | yes |
| 15 | 182 | 7 | attn | `allreduce` | `o_proj` | yes |
| 16 | 193 | 7 | moe | `allreduce` | `moe_combine` | yes |
| 17 | 214 | 8 | attn | `allreduce` | `o_proj` | yes |
| 18 | 225 | 8 | moe | `allreduce` | `moe_combine` | yes |
| 19 | 237 | 9 | attn | `allreduce` | `o_proj` | yes |
| 20 | 248 | 9 | moe | `allreduce` | `moe_combine` | yes |
| 21 | 260 | 10 | attn | `allreduce` | `o_proj` | yes |
| 22 | 271 | 10 | moe | `allreduce` | `moe_combine` | yes |
| 23 | 283 | 11 | attn | `allreduce` | `o_proj` | yes |
| 24 | 294 | 11 | moe | `allreduce` | `moe_combine` | yes |
| 25 | 306 | 12 | attn | `allreduce` | `o_proj` | yes |
| 26 | 317 | 12 | moe | `allreduce` | `moe_combine` | yes |
| 27 | 329 | 13 | attn | `allreduce` | `o_proj` | yes |
| 28 | 340 | 13 | moe | `allreduce` | `moe_combine` | yes |
| 29 | 361 | 14 | attn | `allreduce` | `o_proj` | yes |
| 30 | 372 | 14 | moe | `allreduce` | `moe_combine` | yes |
| 31 | 384 | 15 | attn | `allreduce` | `o_proj` | yes |
| 32 | 395 | 15 | moe | `allreduce` | `moe_combine` | yes |
| 33 | 407 | 16 | attn | `allreduce` | `o_proj` | yes |
| 34 | 418 | 16 | moe | `allreduce` | `moe_combine` | yes |
| 35 | 430 | 17 | attn | `allreduce` | `o_proj` | yes |
| 36 | 441 | 17 | moe | `allreduce` | `moe_combine` | yes |
| 37 | 453 | 18 | attn | `allreduce` | `o_proj` | yes |
| 38 | 464 | 18 | moe | `allreduce` | `moe_combine` | yes |
| 39 | 476 | 19 | attn | `allreduce` | `o_proj` | yes |
| 40 | 487 | 19 | moe | `allreduce` | `moe_combine` | yes |
| 41 | 508 | 20 | attn | `allreduce` | `o_proj` | yes |
| 42 | 519 | 20 | moe | `allreduce` | `moe_combine` | yes |
| 43 | 531 | 21 | attn | `allreduce` | `o_proj` | yes |
| 44 | 542 | 21 | moe | `allreduce` | `moe_combine` | yes |
| 45 | 554 | 22 | attn | `allreduce` | `o_proj` | yes |
| 46 | 565 | 22 | moe | `allreduce` | `moe_combine` | yes |
| 47 | 577 | 23 | attn | `allreduce` | `o_proj` | yes |
| 48 | 588 | 23 | moe | `allreduce` | `moe_combine` | yes |
| 49 | 605 | 24 | attn | `allreduce` | `o_proj` | yes |
| 50 | 616 | 24 | moe | `allreduce` | `moe_combine` | yes |
| 51 | 628 | 25 | attn | `allreduce` | `o_proj` | yes |
| 52 | 639 | 25 | moe | `allreduce` | `moe_combine` | yes |
| 53 | 651 | 26 | attn | `allreduce` | `o_proj` | yes |
| 54 | 662 | 26 | moe | `allreduce` | `moe_combine` | yes |
| 55 | 674 | 27 | attn | `allreduce` | `o_proj` | yes |
| 56 | 685 | 27 | moe | `allreduce` | `moe_combine` | yes |
| 57 | 702 | 28 | attn | `allreduce` | `o_proj` | yes |
| 58 | 713 | 28 | moe | `allreduce` | `moe_combine` | yes |
| 59 | 725 | 29 | attn | `allreduce` | `o_proj` | yes |
| 60 | 736 | 29 | moe | `allreduce` | `moe_combine` | yes |
| 61 | 748 | 30 | attn | `allreduce` | `o_proj` | yes |
| 62 | 759 | 30 | moe | `allreduce` | `moe_combine` | yes |
| 63 | 771 | 31 | attn | `allreduce` | `o_proj` | yes |
| 64 | 782 | 31 | moe | `allreduce` | `moe_combine` | yes |
| 65 | 799 | 32 | attn | `allreduce` | `o_proj` | yes |
| 66 | 810 | 32 | moe | `allreduce` | `moe_combine` | yes |
| 67 | 822 | 33 | attn | `allreduce` | `o_proj` | yes |
| 68 | 833 | 33 | moe | `allreduce` | `moe_combine` | yes |
| 69 | 845 | 34 | attn | `allreduce` | `o_proj` | yes |
| 70 | 856 | 34 | moe | `allreduce` | `moe_combine` | yes |
| 71 | 868 | 35 | attn | `allreduce` | `o_proj` | yes |
| 72 | 879 | 35 | moe | `allreduce` | `moe_combine` | yes |
| 73 | 896 | 36 | attn | `allreduce` | `o_proj` | yes |
| 74 | 907 | 36 | moe | `allreduce` | `moe_combine` | yes |
| 75 | 919 | 37 | attn | `allreduce` | `o_proj` | yes |
| 76 | 930 | 37 | moe | `allreduce` | `moe_combine` | yes |
| 77 | 942 | 38 | attn | `allreduce` | `o_proj` | yes |
| 78 | 953 | 38 | moe | `allreduce` | `moe_combine` | yes |
| 79 | 965 | 39 | attn | `allreduce` | `o_proj` | yes |
| 80 | 976 | 39 | moe | `allreduce` | `moe_combine` | yes |
| 81 | 980 | head (None) | head | `argmax_pack` | `argmax_partial` | no (local) |
| 82 | 981 | head (None) | head | `argmax_allreduce` | `argmax_pack` | yes |
| 83 | 982 | head (None) | head | `argmax_unpack` | `argmax_allreduce` | no (local) |

`argmax_partial` and `argmax_reduce` are local head reductions, outside both requested
constant tuples. They are not additional collectives. `shard.gathers` records Engram
layers 1 and 14 as metadata; neither is an op in this graph. The design's future 83-network-
collective case is **81 allreduces + 2 Engram gathers**, distinct from this enumeration's
83 selected ops (**81 allreduces + 2 local slot ops**).

## Per-token time and discrepancies

Use the requested alpha = **34.68 us** for each allreduce:

```text
attention: 40 × 34.68 us = 1387.20 us = 1.38720 ms
MoE:       40 × 34.68 us = 1387.20 us = 1.38720 ms
argmax:     1 × 34.68 us =   34.68 us = 0.03468 ms
allreduce total:           2809.08 us = 2.80908 ms/token
```

Pack/unpack have local execution cost, but do not incur another network alpha. Charging
83 alpha for the current graph would overcount collective time by **0.06936 ms/token**.
The two future Engram gathers would legitimately add that amount if alpha_G = alpha,
for **2.87844 ms/token** of modeled communication.

For the revised design's full per-token prediction, retain its displayed B = 3.662 GB,
eta = 0.6, BW = 4.8 TB/s:

```text
HBM time = 3.662e9 / (0.6 × 4.8e12) × 1000 = 1.271527778 ms
T (current graph) = 1.271527778 + 2.80908 = 4.080607778 ms ≈ 4.081 ms
T (+ Engram)      = 4.080607778 + 0.06936 = 4.149967778 ms ≈ 4.150 ms
```

| Comparison | Audit minus design, ms/token | Interpretation |
|---|---:|---|
| Allreduce time 2.80908 vs revised section 1's 2.809 | +0.00008 | Rounding only |
| Full modeled time 4.080607778 vs revised 4.081 | -0.000392222 | Rounding only; **0.000 ms discrepancy at the design's precision** |
| Full modeled time with Engram 4.149967778 vs revised 4.150 | -0.000032222 | Rounding only |
| Collective time alone 2.80908 vs old total 1.520 (alpha 3 us) | **+1.28908** | Old total already exceeded by communication alone |
| Collective time alone 2.80908 vs old total 2.101 (alpha 10 us) | **+0.70808** | Same issue at the old higher alpha |
| Current full modeled time 4.080607778 vs old total 1.520 | **+2.560607778** | About +2.561 ms; old total included two gathers |
| Full modeled time with Engram 4.149967778 vs old total 1.520 | **+2.629967778** | About +2.630 ms, comparing the same collective scope |

The revised prediction therefore agrees with the enumerated collective count; the stale
checkout prediction does not apply at the measured alpha. The 4.081 ms total exceeds the
2.80908 ms collective contribution by about 1.272 ms, the design's HBM term, not extra
collectives.

Measurement boundary: the alpha report measures NCCL on 8 H200 GPUs, with the 34.68 us
value from 500 back-to-back 10,240 B allreduces timed by CUDA events (p50). Mirage's NVSHMEM
NVLS path remains unmeasured in that report. Applying that alpha to every op is the requested
latency model, not an end-to-end device measurement. In particular, the graph's head slots
are `(1, 64)` BF16 elements, **128 B**, whereas the design describes a 64 B argmax buffer.
The builder encodes eight bytes of candidate bits into eight BF16 lanes per rank. This is
a documentation payload-size discrepancy, not a missing collective: it still issues one
`argmax_allreduce`. The alpha report does not measure a 128 B allreduce or Engram gathers;
using the same alpha for those is an assumption. No count defect or executable-code change
was needed; the audit records the payload discrepancy here.

## Reproduction commands and validation

Run from this worktree's root. The existing shared virtualenv supplies NumPy and pytest;
`PYTHONPATH="$PWD"` selects this checkout. No dependencies were installed.
The enumeration command validates all eight ranks:

```bash
PYTHONPATH="$PWD" /home/ckl/projects/superinfer/.venv/bin/python - <<'PY'
import json
from collections import Counter
from pathlib import Path
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.tp_shard import ALLREDUCE_OPS, ARGMAX_SLOT_OPS, tp_shards

cfg = json.loads(Path("tests/server/models/checkpoints/deepseek_v4_1/config.json").read_text())
plan = build_v41_graph(cfg, batch=1, seq_len=2048, max_new=256,
                       dtype="bf16", include_mtp=False, argmax_tasks=1)
shards = tp_shards(plan, world=8, config=cfg)
selected = set(ALLREDUCE_OPS) | set(ARGMAX_SLOT_OPS)
layers = plan.derived["num_hidden_layers"][0]
assert layers == 40
assert set(ALLREDUCE_OPS).isdisjoint(ARGMAX_SLOT_OPS)
reference = [(o.index, o.layer, o.stage, o.name) for o in shards[0].plan.ops]
for shard in shards:
    ops = shard.plan.ops
    assert [(o.index, o.layer, o.stage, o.name) for o in ops] == reference
    counts = Counter(o.name for o in ops if o.name in selected)
    assert counts == {"allreduce": 80, "argmax_allreduce": 1,
                      "argmax_pack": 1, "argmax_unpack": 1}
    actual = Counter((o.layer, ops[o.index - 1].name)
                     for o in ops if o.name == "allreduce")
    expected = Counter((layer, producer) for layer in range(layers)
                       for producer in ("o_proj", "moe_combine"))
    assert actual == expected, (actual - expected, expected - actual)
    assert sum(o.name in ALLREDUCE_OPS for o in ops) == 2 * layers + 1 == 81
    assert len(ops) == len(plan.ops) + sum(counts.values()) == 984
    assert [layer for layer, _ in shard.gathers] == [1, 14]
    head = [o for o in ops if o.name.startswith("argmax_")]
    assert [o.name for o in head] == ["argmax_partial", "argmax_pack",
                                    "argmax_allreduce", "argmax_unpack", "argmax_reduce"]
    assert all(o.layer is None for o in head)
    print(f"rank {shard.rank}: allreduce=80, argmax_allreduce=1, "
          "argmax_pack=1, argmax_unpack=1; collectives=81; selected=83; total_ops=984")
count = len(shards[0].allreduces)
print("collectives_per_token", count)
print("collectives_equal_81", count == 81)
print("count_delta_from_81", count - 81)
print()
print("| Entry | Shard op index | Layer | Stage | Op name | Immediately after | Collective? |")
print("|---:|---:|---|---|---|---|---|")
entry = 0
for op in shards[0].plan.ops:
    if op.name not in selected:
        continue
    entry += 1
    layer = "head (None)" if op.layer is None else str(op.layer)
    after = shards[0].plan.ops[op.index - 1].name
    collective = "yes" if op.name in ALLREDUCE_OPS else "no (local)"
    print(f"| {entry} | {op.index} | {layer} | {op.stage} | `{op.name}` | `{after}` | {collective} |")
assert entry == 83
PY
```

Read the pinned source reports and compare the builders/config:

```bash
git rev-parse HEAD
git show 3e1acef5c3d5c08d077a39958ad7395ae6a84a6c:docs/reports/8card-design.md
git show 9e103aed4874155a9fa362c99cb0c2db4253c989:docs/reports/alpha-measured-8xh200.md
git show 9e103aed4874155a9fa362c99cb0c2db4253c989:docs/reports/8card-design.md
git diff 3e1acef5c3d5c08d077a39958ad7395ae6a84a6c 9e103aed4874155a9fa362c99cb0c2db4253c989 -- superinfer/mpk/builders/tp_shard.py superinfer/mpk/builders/deepseek_v4_1.py tests/server/models/checkpoints/deepseek_v4_1/config.json
```

Recompute the arithmetic:

```bash
python3 - <<'PY'
from decimal import Decimal as D
alpha_ms = D("34.68") / 1000
ar_ms = 81 * alpha_ms
hbm_ms = D("3.662") / (D("0.6") * D("4.8"))
print("alpha_us", alpha_ms * 1000)
print("allreduces_ms", ar_ms)
print("local_slot_overcount_ms / future_gathers_ms", 2 * alpha_ms)
print("HBM_ms", hbm_ms)
print("T_ms", hbm_ms + ar_ms)
print("T_with_Engram_ms", hbm_ms + ar_ms + 2 * alpha_ms)
print("collectives_minus_old_1.520_ms", ar_ms - D("1.520"))
print("collectives_minus_old_2.101_ms", ar_ms - D("2.101"))
print("T_minus_revised_4.081_ms", hbm_ms + ar_ms - D("4.081"))
PY
```

Enumeration assertions and the complete table were rerun and verified on `cx-ranks`.
All eight ranks contain exactly 81 network collectives; the arithmetic output is:

```text
alpha_us 34.68000
allreduces_ms 2.80908
local_slot_overcount_ms / future_gathers_ms 0.06936
HBM_ms 1.271527777777777777777777778
T_ms 4.080607777777777777777777778
T_with_Engram_ms 4.149967777777777777777777778
collectives_minus_old_1.520_ms 1.28908
collectives_minus_old_2.101_ms 0.70808
T_minus_revised_4.081_ms -0.000392222222222222222222222
```

Validation is CPU-only. These are modeled times, not an end-to-end device benchmark.
