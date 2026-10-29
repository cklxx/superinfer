# Run-7 draft-row acceptance check

0060 (#413) refreshes all k draft rows independently of the target's live rows. Run 7 must check the **full step**, not extrapolate from the bounded HC replay: at fixed k5/R6, run prefill skip **off/on/on/off**, using the same frozen mixed-ten prompts, checkout, native series, weights, output extent and other flags. Both same-mode repeats and both cross-mode pairs must have **identical decoded IDs and full acceptance histograms**. No tolerance, subset histogram or rows8 substitution is permitted.

This is a CPU analysis step after the four launches in `docs/h200-run7-plan.md`; it does not launch, rent or authorize a node. Follow that plan's containment, idle-check, source-completeness, return-code/verdict and pull prerequisites. A leftover result file is not proof of a successful launch. Keep the argv, flags, source revision, patch stamp, raw results, exit codes and logs for every launch.

## Command

After pulling the four runs and their frozen prompts, supply retained run-6 inputs explicitly:

```bash
"$PY" -I scripts/run7-draft-rows.py --run "$RUN" \
  --baseline "$RUN6_K5_RESULT" --baseline-prompts "$RUN6_PROMPTS" \
  > "$RUN/draft-rows-comparison.log"
```

`RUN` contains `prompts/mixed.json` and `skip-0-1/result.json`, `skip-1-1/result.json`, `skip-1-2/result.json`, `skip-0-2/result.json`. `RUN6_K5_RESULT` is an **untraced world4 k5** result, not the top2 baseline, k4 result or a rounded scalar. `RUN6_PROMPTS` is its retained input file. The script refuses any prompt-ID difference; if regenerated run-7 inputs differ, report that as incompatible historical inputs rather than silently selecting a different set.

The CLI validates exactly the ten names, Assistant/think suffix, world/k/role/rank agreement, untraced capture, fixed R6, nonempty integer IDs, positive decode counts, and the relationship between full histogram counts, prefill passes and decode passes. It runs the existing public `prefill_skip_ab.py` four times: off/off, on/on, then both cross pairs. A failed same-mode control stops analysis before interpreting the switch. Neither that checker nor its equality criteria changes.

`RUN7-DRAFT-ROWS: PASS` means all four repeat comparisons passed and historical analysis completed. It is **not** a model-correctness, throughput, or improvement verdict. The JSON includes checker output, per-prompt and aggregate token/pass counts, tau, delta tau and SHA256/path provenance for all seven inputs. It uses off-1 as representative after equality succeeds, rather than pooling identical repeats as additional observations. Tau is computed from integer counts, not trusted from an embedded rounded field. Unequal historical/current decoded counts are explicitly labelled; a larger tau is not asserted to be caused by 0060.

## Historical reference

**MEASURED artifact-derived run-6 baseline**, four H200s, k5, ten prompts, retained at:

- `/data/tmp/run6/pull/v9/superinfer/lab/runs/node-run3-20261028T165950Z-ef35321/node-dspark-20261028T171757Z/result.json`
- `/data/tmp/run6/pull/v9/ref-check/runs/accept-all-20261028T170138Z/prompts.json`

The report recomputes **27,712 decoded tokens / 8,459 decode passes = tau 3.276037356661544**, the unrounded source behind the run-6 report's 3.276. This derivation was checked by running the CLI with retained run6 data in all four comparison slots; that is a **schema/self-comparison smoke check only, not run7 repeat evidence**. Independent C10 rederivation by si-world4 confirmed both integer sums, all ten prompt counts, and the ratio from that exact result (SHA256 `62bbbbaca7e1154de40ca524db8cd6403f5443bf181ba103d1259833cf54e7c3`). No run7 measurements exist in this change.

This baseline predates 0060 and other intervening changes. Even with matching prompt IDs and output extents, generated histories, arithmetic paths and configuration can differ. The result is a historical before/after observation, **not an isolated causal estimate of the draft-row fix**. Supplied prompt files cannot independently prove what an unrelated runtime consumed. An isolated fix effect needs a separately authorized matched old/new experiment; this step does not add GPU reruns to the plan.

## CPU regression

```bash
.venv/bin/python -I scripts/run7-draft-rows-check.py
```

Synthetic subprocess cases check the exact output counts/delta and reject same-mode ID and histogram mutants, a cross-mode-only ID mutant, missing repeats/prompts, duplicate names, wrong k/rows/rank agreement, traced results, inconsistent/zero counts and mismatched historical prompt IDs. These are report-boundary tests, not H200 evidence. The device-free gate runs this checker.

## Not verified

Run7 same-mode and cross-mode equality, actual tau change after 0060, H200 timing, and the cause of any MPK/reference acceptance gap. A histogram failure remains a failure even if decoded IDs match. A lower/higher historical tau remains a reported observation, not an automatic pass/fail threshold or proof of numerical causality.
