# Worker brief — SPEC: speculative decoding, wired and measurable

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.

## What it is, precisely: DSpark

Use the engine's own names, not "MTP" or "speculative decoding" in general. In this release:

- **DSpark** is the draft scheme. Its own config fields, read from the checkpoint
  `text_config` (`deepinfer/hugging_face/config.py:181-189`): `dspark_block_size`,
  `dspark_target_layer_ids`, `dspark_target_attn_input`, `dspark_markov_rank`,
  `dspark_noise_token_id`, `dspark_n_routed_experts`, `dspark_num_experts_per_tok`.
  For DeepSeek-V4.1-Flash the draft is a 128-expert MoE with top-3 routing.
- **DFlash** is the draft head implementation under
  `deepinfer/model_executor/models/mtp/dflash.py`, including a confidence head whose temperature is
  `DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` and whose capture granularity is
  `DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL` (default 8).
- **Confidence-scheduled verification** is the README's name for the verification loop: the draft
  length is not fixed, the confidence head decides how many drafts to verify per step.
- Draft depth is `DEEPINFER_USE_NEXTN_DECODE` (default 5) with
  `DEEPINFER_ENABLE_MTP_VARLEN` to allow a varying length; backtracking is bounded by
  `DEEPINFER_MAX_BACKTRACKING_TOKENS` (`environ.py:128-141`).
- DeepSeek-V4.1-Flash carries `num_nextn_predict_layers = 3`, so three draft layers exist in the
  checkpoint.

Your surface knob must therefore be named after DSpark, and `m-spec.yaml` must sweep
`DEEPINFER_USE_NEXTN_DECODE` in {0,1,3,5} with the confidence head on, which is the mechanism that
actually varies.

## What already exists (do not rebuild it)

`deepinfer/` ships a draft-and-verify path: `DEEPINFER_ENABLE_MTP_VARLEN`,
`DEEPINFER_USE_NEXTN_DECODE` (default 5 draft positions), a confidence head
(`DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE`), and the verification in
`deepinfer/model_executor/models/deepseek.py` plus the sampler. `docs/reviews/sm90-gaps.md` §2 already
lists it as present machinery that must not be reimplemented.

## What is missing, and is your job

1. **It is not reachable from the serving layer.** The surface has no way to say "use speculation,
   with this draft length" and no way to report what happened. Add a single request-scoped knob and a
   single reported field, no more:
   - request: a `speculation` object on the native `/generate` body and an
     `openai`-compatible extension for chat/completions, both defaulting to engine policy;
   - response: one field per finished request in the terminal chunk: `accepted_tokens`,
     `drafted_tokens`, `acceptance_rate`. Streamed deltas must not change shape.
   Any change to `EngineRequest`/`TokenDelta` needs a `docs/CHANGE-REQUESTS.md` entry first, and the
   entry must say why the existing fields cannot carry it.
2. **Correctness under stream + stop conditions.** Tests: speculation with a stop string, with
   `stop_token_ids`, with abort mid-stream, and with the token count reaching `max_new_tokens`
   exactly. The last one is where draft-verify usually emits one token too many.
3. **Batch invariance.** `DEEPINFER_BATCH_INVARIANT=1` and speculation interact: prove with a test
   that the same seed and prompt produce the same tokens with and without a batch neighbour, or
   record the exact condition where they do not.
4. **A measurement config for the lab.** Add `lab/configs/m-spec.yaml`: batch 1, 2048 in / 256 out,
   draft lengths {0,1,3,5}, one GPU, decision rule "ITL improves by ≥15% with acceptance ≥ 0.6 and
   identical tokens". This is the experiment that decides whether speculation ships on by default.
5. **A negative result is acceptable.** If the engine's speculation cannot be enabled on SM90 without
   a kernel that does not exist, say so with the file:line and put the blocker in the report, rather
   than shipping a flag that silently does nothing. A flag that silently does nothing is worse than
   no flag.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/http tests/server/text
```

plus one end-to-end run against `--engine stub` showing the three new response fields in a terminal
chunk, pasted in the report.

## Report

`docs/reports/spec.md`: the knob and the field as implemented, the change-request entry, the four
correctness tests, the batch-invariance result, the `m-spec.yaml` decision rule, and the honest status
of speculation on SM90 with file:line evidence.
