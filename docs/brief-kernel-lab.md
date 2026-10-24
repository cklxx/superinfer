# Kernel lab brief — best-per-role kernels and a real experiment harness

Owner's verdict: 「H200 的 kernel 明显不是最好的，自动化实验也没设计。让 o55 主控多开几个 CodeX
worker 都做好。」 He is right on both counts:

- The kernel table names one option per role with a fallback, but nothing ranks them. On SM90 two
  roles resolve to a plain-torch fallback (`torch_sparse_attention`, `torch_bf16_einsum`) while
  better SM90 paths exist elsewhere in the research (`docs/research/research-sm90-opts.md`).
- There is no automated experiment harness. `docs/boot-plan.md` is a hand-run plan, and M1–M7 in
  `docs/reviews/sm90-gaps.md` §3 are prose. One H200 hour spent by hand is one hour of measurement
  that cannot be repeated or compared.

This round fixes both. You are the lead; dispatch workers in parallel.

## Deliverable 1 — `lab/` automated experiment harness (highest priority)

A config-driven runner, no GPU required to develop against a fake backend:

- `lab/configs/*.yaml`: one file per experiment. Fields: model family, backend, precision profile,
  kernel overrides, batch sizes, input/output lengths, context lengths, repetitions, warmups,
  seeds, abort conditions, and the decision rule this experiment answers.
- `lab/run.py`: runs a config to completion, writes one JSONL record per measurement and one
  `summary.json` per run. Records must include: the resolved kernel name per role (read it from the
  profile, not from a log string), TTFT, p50/p95 inter-token latency, accepted tokens/s, peak HBM,
  fallback-hit count, and the git SHA.
- `lab/compare.py`: takes two or more run directories and prints a table with a verdict per decision
  rule (`better / worse / inconclusive`), never a raw pile of numbers.
- `lab/report.py`: renders the summary into a Markdown block that can be pasted into `docs/`.
- A fake device backend so the whole pipeline runs on this machine end to end, with `--dry-run`
  producing synthetic measurements for the harness itself. The harness must be tested here.
- Determinism: same config + same seed = same record shape; the runner refuses to start if the git
  tree is dirty unless `--allow-dirty`.

## Deliverable 2 — best-per-role kernel ranking for SM90

Produce `docs/kernels-ranking.md`. One row per role in `deepinfer/kernels.toml`:

| role | current SM90 choice | best known SM90 kernel | source | delta class (equal / better / not-ported) | what it would take |

Use `docs/research/research-sm90-opts.md` and `docs/research/research-glm53.md` as inputs, and check
the pinned upstream repos for SM90 code before calling a kernel "not-ported". Rules:

- "better" needs a published number or a first-principles bound, with the source URL.
- "not-ported" needs the file that proves it: e.g. FlashMLA's V4.1 sparse decode is SM100-only.
- Rank the two roles that today fall back to plain torch first (`attention`, `absorb_einsum`), then
  MoE, then the indexer roles.

## Deliverable 3 — kernel selection that can choose per shape

Today the table picks one option per role. Where a role has more than one viable option (for example
contiguous vs masked grouped GEMM, or two decode-index kernels), selection must be able to switch on
call facts (`M`, batch, context, EP size). Implement:

- an ordered option list per role with `when:` conditions on call facts (the schema already supports
  `facts`; extend it if a needed fact is missing),
- a resolution function that returns the chosen option plus the reason string, logged once per
  process,
- a test per condition, and a drift test that fails when a `when:` key is not produced by any caller.

## Deliverable 4 — pre-registered experiments

`docs/experiments.md`: every experiment as a row with hypothesis, config path, cost in GPU-minutes,
the decision rule, and the artifact it produces. Seed it from M1–M7 but make each one runnable by
`lab/run.py <config>`. Nothing in this file may be a number typed by hand; costs come from
`lab/estimate.py` given the config.

## How to run this round

Dispatch at least three workers in parallel, each with its own worktree and brief:

- **LAB-HARNESS**: `lab/run.py`, `lab/compare.py`, `lab/report.py`, fake backend, tests.
- **LAB-RANK**: `docs/kernels-ranking.md` plus the per-role evidence; no code changes.
- **LAB-SELECT**: per-shape selection in `kernels.toml` + resolver + tests.
- **LAB-EXPTS**: `docs/experiments.md` + `lab/estimate.py` + one config per experiment.

Integrate in that order; gate green after each merge. Everything must run on a laptop with no GPU.

## Report

`docs/reports/kernel-lab.md`: the harness's own test count, one real `lab/run.py --dry-run` artifact,
the ranking table's counts (equal / better / not-ported), the selection tests, and the total
GPU-minutes your `lab/estimate.py` computes for the whole pre-registered suite.
