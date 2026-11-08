# FP8 on the real Markov table: the CPU pre-gate says no at the bias level, 2026-11-08

`FP8-MARKOV: E4M3 per-row weights keep 94.75% of the Markov bias argmax over 2,173 real
inputs (top-5 overlap 95.67%, max relative logit error 6.16%). The table is not selection-
preserving in isolation; the real-acceptance arm on the NVL node decides whether that
matters once the base logits and the sampler are added.`

CPU-only apart from a $0.29 rented node used to download the checkpoint shard. Every
number is MEASURED (`fp8-markov-2026-11-08`) or MODEL (the caveat arithmetic). No claim is
made about served acceptance.

## What was measured

The pinned checkpoint (`deepseek-ai/DeepSeek-V4.1-Flash`, revision `314113f8…`) keeps the
DSpark Markov head in shard `model-00046-of-00048.safetensors`:

| Tensor | Shape | dtype |
| --- | --- | --- |
| `mtp.2.markov_head.embed.weight` (`markov_w1`) | 129,280 × 256 | bf16 |
| `mtp.2.markov_head.head.weight` (`markov_w2`) | 129,280 × 256 | bf16 |

`fp8_projection_gate.py` computes `X @ W.T` in full precision and with E4M3 weights (the
kernel's per-row scale, peak → 448), and compares the top-1 over the vocabulary. The
2,173-input run uses 236 ids from the trace (the 128 highest-frequency output-token ids
plus 128 uniform) and 1,940 further uniform vocabulary ids, deduplicated. A 236-input run
agrees.

| Arm | Top-1 kept | Top-5 overlap | Max rel. error | Margin delta | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| W8A16, 2,173 inputs | 2,059/2,173 = **94.75%** | 95.67% | 6.16% | 0.73 | FAIL (≥99.9%) |
| W8A16, 236 inputs | 222/236 = 94.07% | 95.59% | 4.83% | 0.63 | FAIL |
| W8A8, 236 inputs | 219/236 = 92.80% | 94.66% | 8.41% | 0.70 | FAIL |
| `markov_fp8_gate.py` proxy, 2,048 rows | 1,789/2,048 = 87.35% | — | 1.00 | — | FAIL |

The proxy gate (`markov_fp8_gate.py`, #506) checks each row's internal argmax, which is not
the selection for a GEMV; it fails too, but on a different quantity. The projection gate is
the one that measures the token choice.

## Why this is a warning, not a kill

The gate feeds the Markov bias alone. In the step the bias is added to the draft LM head's
base logits and then a Gumbel draw selects the token, so a bias-argmax flip changes the
token only when the base+bias margin is small. The gate is therefore an upper bound on the
damage, with the most favourable scale granularity (per-row). It does say the table is not
selection-preserving, so the next step is the real-acceptance arm, not a smaller threshold:

- bf16 control and FP8 arm, three repeats each, interleaved, on the pinned load;
- gate: real AL within 0.078 of bf16 with the run CI; any larger loss rejects FP8;
- run the same test for the draft LM head with its real hidden states (the checkpoint has a
  shared top-level `head.weight`; the MTP module owns no separate LM head).

## Artifacts

`/Users/flora/aa-perf-smoke/fp8_gate_w8a16.json`, `fp8_gate_w8a8.json`,
`fp8_gate_big.json`. The node was destroyed; the checkpoint shard is not kept.
