# Brief — rehearse the boot sheet and return the verdict (worker BOOTSHEET)

Goal: before the owner rents any GPU, every step of the boot plan must have run here against the fake backend, and the
file that the operator will follow must exist and end with a verdict.

Read first: `docs/boot-plan.md` (steps S0, M1, M2, M3, M7, S3 with their budgets and abort rules), `lab/run.py`,
`lab/configs/*.yaml`, `scripts/boot-check.sh`, `docs/testing-policy.md`.

Deliver, on branch `bootsheet`:

1. `scripts/boot-rehearse.sh` — runs every step of the plan in order against the fake backend, prints one line per step
   with exit code and elapsed seconds, exits non-zero at the first failure, total under 180 seconds. No GPU, no network.
2. `docs/boot-execution.md` — the operator sheet: six steps in order; for each: the exact command, the time cap, the pass
   rule as a number, the abort rule, and the single command that proves it passed. Then a section "what only a device can
   settle", at most six bullets, each naming the claim and the step that answers it.
3. The last line of `docs/boot-execution.md` must be exactly one of:
   `RENTAL: GO — 8xH200, 175 GPU-min, first abort at <step>`
   `RENTAL: NO-GO — <one blocker>` plus the command that proves it.
4. Record the rehearsal result in the same file: the six exit codes and the total wall time.

Acceptance (paste the output):

```sh
bash scripts/boot-rehearse.sh; echo "exit=$?"
tail -1 docs/boot-execution.md
.venv/bin/python -m pytest -q tests | tail -1
```

Rules: numbers only. Do not weaken a check to reach GO. If a planned step cannot run here, fix the step now, not on the
node. Do not touch `superinfer/` or `deepinfer/`; this is a scripts-and-docs branch. Do not push, do not merge.
