# superinfer: the next five items, CPU-only, one PR each

Owner: kailun. Reviewer of every PR: the owner, who reads the diff and runs the tests. These are
tooling/analysis artifacts, not perf or accuracy claims, so no GPU evidence is required — but every
perf number that appears must be labelled MEASURED (with its run id) or MODEL, and nothing may claim
an end-to-end gain.

## 1. First real DRAFTER-REPLAY number

- Input: `superinfer/reports/data/real-load/histories.json.gz` (93 recorded agent histories,
  `{role, content}` text).
- Tokenizer: the V4.1 `tokenizer.json` that came with the survey (`~/superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json`).
- Work: a small script that turns each history into `{prompt_ids, output_ids}` (prompt = everything
  before the last assistant turn, output = that turn), then run
  `python3 superinfer/bench/drafter_replay/suffix_lookup.py <file> --k 5`.
- Deliverable: `docs/reports/drafter-replay-real-load.md` with the `DRAFTER-REPLAY:` line, the
  per-position acceptance, and a sentence naming which no-training drafter options deserve a device
  run (suffix lookup vs n-gram vs block verification), with the acceptance each would need to break
  even against the served DSpark AL 3.86.

## 2. TP-sharded Markov head: the CPU equivalence test that is missing

- Existing: `superinfer/kernels/draft_markov/` (shard, check, time) and CLAIMS records 1–2;
  173.8 → 55.7 µs on a 1×H200 slice, +98.6 µs net of a 19.5 µs exchange.
- Missing: a test that the per-rank shard GEMV plus the cross-rank argmax exchange reproduces the
  full replicated GEMV's selected token, including the tie rule (lowest index wins) and the
  vocabulary split at a non-multiple of the rank count.
- Deliverable: `superinfer/kernels/draft_markov/test_shard_equivalence.py`, pure Python, with a
  mutant that reverses the tie rule and must fail.

## 3. Adaptive verification on the B base: an offline cost model

- Fact: the only row is 10-30, "about +1 ms per step", on stack A (defaults 413.2). On B nothing
  exists.
- Work: from the recorded verify graph (`superinfer/reports/data/*/run56*` and the nsys-derived
  tables in `decode-bottlenecks-2026-11-01/`), compute what adaptive verification changes in the
  graph: it replaces a fixed verify width with a data-dependent one, so the model is (expected
  accepted tokens) vs (extra launches + a host readback). Produce the break-even in µs/step.
- Deliverable: `docs/reports/adaptive-verification-b.md` with the MODEL arithmetic and the exact
  measurement that would settle it (one number: µs/step on B at the served mix).

## 4. The Nov 1 acceptance experiment, 3 repeats per configuration

- Existing evidence: AL 3.9042 (draft-prep graph off) vs 3.8621 / 3.8676 (on), one run each;
  block verification 862 paired, 3.9169 vs 3.9042 (+0.0127, threshold 0.078).
- Work: a runnable protocol script that fixes the seed list, the prompt set, the sampler
  temperature, and runs each configuration three times interleaved (ABABAB), reporting mean,
  spread and whether the 0.042 difference survives 3×.
- Deliverable: `scripts/accept-repeat.sh` + `docs/reports/accept-repeat-protocol.md`. It must print
  a single verdict line `ACCEPT-REPEAT: ...` and refuse to run without a device.

## 5. The scorecard spec

- Deliverable: `docs/reports/scorecard.md`: Artificial-Analysis-style, one table, columns = latency
  (TTFT p50/p95), throughput (tok/s/user p50), acceptance (AL, τ), quality (gsm8k, long-context),
  cost ($/1M output tokens at the measured rate), across 1K / 10K / 100K prompts and a multi-turn
  agent session. State which cells we can fill today from runs 52/56/57/58 and which are empty.
