# Run-6 agent-edit acceptance: comparison limits

Read-only investigation, 2026-10-29. This note identifies differences supported by retained artifacts and source. **It does not measure patch 0060's effect or attribute the acceptance gap to one cause.** No new H200/GPU runs were performed.

## Retained inputs

- **M:** `/data/tmp/run6/pull/v9/superinfer/lab/runs/node-run3-20261028T165950Z-ef35321/node-dspark-20261028T171757Z/result.json`
- **R:** `/data/tmp/run6/pull/v9/ref-check/runs/accept-all-20261028T170138Z/accept.json`
- **P:** the sibling `prompts.json` beside R.
- **Launch provenance:** `/data/tmp/run6/pull/v9/superinfer/lab/runs/node-run3-20261028T165950Z-ef35321/6-dspark.log` names P and records the Assistant/think check.

Numbers below are **MEASURED-artifact-derived**, not model predictions. The analysis worker and si-green independently recomputed the two prompts' counts and first mismatches from M/R. Reference stepping uses the exact rule in `scripts/node_reference.py:837-864`.

## The horizons and continuations differ

| Prompt | MPK decoded / decode passes = tau | Reference simulated commits / steps = tau | Reference saved IDs |
|---|---:|---:|---:|
| agent-edit-hints | 2020 / 641 = 3.151326 | 256 / 66 = 3.878788 | 256 |
| agent-edit-rename | 2206 / 921 = 2.395223 | 253 / 61 = 4.147541 | 256 |

The reference rename value in this retained artifact is **4.147541**, not the approximate 3.7 quoted earlier in coordination.

MPK uses the longest prompt plus `--out` as the graph-wide extent (`dspark_launch.py:345-348,387-400`). Here that is 3440 + 256 = 3696 positions. Thus hints receives 3696 - 1676 = 2020 decoded tokens, and rename 3696 - 1490 = 2206. Setting `DSPARK_OUT=256` on the multi-prompt agent set does **not** make every prompt's decode horizon 256.

The reference saves 256 greedy IDs but its offline simulator starts at j=0, takes accepted prefix m plus one bonus, advances j by m+1, and continues only while `j + k < len(greedy)`. It therefore stops at j=253 for rename. Its numerator is simulated advances, not blindly the saved-ID count. MPK's reported tau instead uses saved decoded IDs over histogram passes minus prefill passes. These are different workload horizons and subtly different boundary conventions.

The histories also diverge early:

| Prompt | First differing decoded index (zero-based) | MPK token | Reference token |
|---|---:|---:|---:|
| agent-edit-hints | 7 | 16 | 304 |
| agent-edit-rename | 19 | 33 | 13394 |

After those positions, the two models are accepting against different generated content. Even a matched 256-token horizon would **not** imply matched histories, backbone/KV state or draft inputs. Whole-run histograms cannot recover exact first-256 MPK tau: the result saves output IDs and aggregate bins, not chronological pass acceptance counts.

## What can and cannot explain the gap

**Think framing is matched in this comparison.** P ends both prompts with `[128804, 128821]` (Assistant/think), and M's launch uses P. Older no-think experiments are not the source of these within-run numbers.

**The high-level draft-input and Markov-chain protocols agree.** Both seed the first draft token with the golden/bonus token, put noise in the remaining draft slots, and chain the Markov bias through prior predicted draft tokens rather than teacher-forcing the true future tokens. Sources:

- `scripts/node_reference.py:599-604,654-695`;
- `superinfer/mpk/builders/dspark_draft.py:155-160`;
- `superinfer/mpk/builders/dspark_heads.py:105-125`;
- `superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_dspark_hopper.cuh:99-122`.

That does not prove their actual tensor inputs agree. Reference backbone generation is one-token-at-a-time, with draft blocks sampled at each position and speculative stepping simulated offline. MPK verifies six rows at once and shifts its draft window from accepted rows. Target numerics, retained state and subsequent histories can differ.

**Head precision differs.** The pinned reference's `ParallelHead` stores weights and produces logits in FP32 (`/data/tmp/si-b2/v41-inference-1bae0e10/inference/model.py:999-1019`); its draft head adds the Markov bias to those logits before sampling (`:1147-1156`). The source snapshot is the pinned model implementation checked by `scripts/node_reference.py`. Run-6 generated MPK code uses BF16 target/draft projections, Markov residual projection and argmax inputs (M's sibling `mpk-dspark-qwialdbu/test_rank0.cu:8993-9001,9101-9137`). This establishes an arithmetic-path difference, **not its causal contribution**. Target-top2 margins may help investigate, but cannot by themselves identify the source of a difference.

**Both prompts were exposed to the old draft-row bug.** Hints and rename have final R6 prefill chunks of two live rows, below the five-row draft width. 0060 removes that target-row coupling, as documented in `prefill-draft-rows.md`. The old skip-only comparison changed their pass counts with unchanged output IDs, but skip on/off is **not** an old/new-0060 experiment. The amount of tau recovered by 0060 remains unmeasured.

## Next measurement boundary

The run-7 skip ABBA experiment and `run7-draft-rows.py` test exact repeat/histogram equality and report the historical full-horizon change. They do not isolate 0060 from other intervening changes.

For horizon-matched agent acceptance, prefer an optional exact per-pass record in the existing mixed-ten top2 diagnostic phase rather than extra singleton load/compile phases. Such a report must explicitly say **unfused-target diagnostic**, not production-head throughput. It must match the reference's `j+k<256` stop convention and preserve the actual pass sequence; no reconstruction from IDs, aggregate bins or host polling is exact. Current `_StepPoller` can miss device transitions, `num_new_tokens` is overwritten each pass, and the existing tail trace holds only the first 16 iterations including prefill. None supplies the required history today.

Any new capture requires opt-in default identity, bounded compilation and black-box boundary tests. It is **not a run-7 launch prerequisite**: if it is not merged before rental, retain the unmatched-horizon caveat. No trace implementation or extra node phase is added by this note.
