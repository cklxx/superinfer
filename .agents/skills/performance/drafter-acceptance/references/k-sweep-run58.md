# Draft length k = 5 / 6 / 7 with the block-5 drafter

Source: superinfer/reports/b-base-ks1-2026-11-07.md; superinfer/docs/optimization-log.md Acceptance 11-07. Load: real sampler real160 c1 ×80, T 0.7, standard rejection, unpaired, 4×H200 SXM.

k5 → ITL p50 4.961 ms, 453.7 tok/s (AL and positions → drafter-acceptance) ← MEASURED(run 58)
k6 → AL 2.869, ITL 5.139 ms (+3.6%), decode time per output token −9.1%; P(accept) .692 .457 .299 .197 .135 .089 ← MEASURED(run 58)
k7 → AL 3.177 (+0.112), ITL 5.317 ms (+7.2%), per token −2.8%; positions 6/7 .130/.070 ← MEASURED(run 58)
mechanism → bidirectional intra-block attention: an untrained slot lowers every earlier position
dense pins → v4 rows 7/8 keep dense pinned at k=6/7 (cost ≈ 6-row) ← MEASURED(dt3r2, 1×H200 NVL)
reopen ? a drafter trained for block ≥ 6 : closed
