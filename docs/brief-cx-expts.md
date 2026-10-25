# Worker brief — CX-EXPTS: pre-register the experiments and price them

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`, then
`docs/reviews/sm90-gaps.md` §3, `docs/boot-plan.md`, `lab/`, `bench/`, `docs/kernels-ranking.md`.

## Your job

1. `docs/experiments.md`: one row per experiment, each with hypothesis, model family, the `lab/config`
   path that runs it, the decision rule, the artifact it produces, and its GPU-minutes. Seed from M1,
   M2, M3, M7, S3 plus three you add: precision (fp8 vs w4a16 vs w4a8 on the same weights), DSpark
   draft depth {0,1,3,5}, and small-kernel fusion on/off. Nothing typed by hand: the GPU-minutes column
   is produced by `lab/estimate.py`.
2. Every row must be runnable: `lab/configs/<name>.yaml` exists for it, `lab/run.py --dry-run` completes,
   and `lab/estimate.py` prints the same cost the table claims. A row whose config is missing is a
   defect you fix, not a TODO.
3. A machine check as the last act: a script that, for every row of `docs/experiments.md`, opens its
   config, runs the estimator and asserts the documented cost matches; print
   `SELF-CHECK n/n rows agree`.
4. `docs/reports/cx-expts.md`: the table, the self-check output, the total GPU-minutes, and the two
   experiments you refused to include and why.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/python lab/run.py --dry-run lab/configs/m1_gemm.yaml
```
