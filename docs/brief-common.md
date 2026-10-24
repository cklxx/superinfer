# superinfer worker brief — common rules (read first)

Repo: `~/projects/superinfer` (origin `git@github.com:cklxx/superinfer.git`).
Freeze commit: `61bfbc7`. Every worktree and branch is cut from it.
You work ONLY inside your own worktree. Never touch the main checkout, never push, never merge.

## Read order, per group

1. This file.
2. `docs/parallel-plan.md` — your group's section: owned paths, items to fill, must-not-touch, acceptance.
3. `docs/todo.md` — your tasks `T-<X>*`, in order. Each has an acceptance command and a done-definition.
4. `docs/internal-api.md` — the signatures that are frozen.
5. `docs/api.md` and `docs/openapi.yaml` — only for group A and for callers of the routes.
6. `docs/kernels.md` — only for groups E and G.

## Frozen contract

Signatures, struct fields, enum variants, the route table, and every seam in `docs/internal-api.md`
are frozen. If you believe one must change, write one line to `docs/CHANGE-REQUESTS.md` in your
worktree and work around it. Do not change the seam.

## Owner decisions (these answer the D-n items in `docs/round1-report.md`)

| ID | Decision |
|---|---|
| D-2 | `deepinfer/` is never edited, and no new files are added there. Ports live in `superinfer/models/ports/`. |
| D-4 | Verified `config.json`: Kimi-K3 `architectures=["KimiK3ForConditionalGeneration"]`, `model_type="kimi_k3"`; GLM-5.3-Flash `architectures=["Glm5NextForConditionalGeneration"]`, `model_type="glm5_next"`. Cite these two in the registry. |
| D-5 | `n > 1` and batched prompts are rejected with 400. No emulation. |
| D-7 | No auth this round. |
| D-8 | Server-side `stop_token_ids` is accepted, including the one extra decoded token. Document the cost. |
| D-10 | Request bodies stay strict (`extra="forbid"`). Rejected-field tests stay. |
| D-11 | The prefix index ships, but reuse happens only where the engine exposes it. Keep the interface; do not fake retention. |
| D-14 | `vendor/` submodule pins are untouched this round. An H200 profile records what it needs; it does not move a pin. |
| D-17 | Force the unfused attention path from the adapter side, with a config flag inside `superinfer/`. If it cannot be done without a `deepinfer/` edit, write it to `docs/CHANGE-REQUESTS.md` and leave the flag raising a clear error. |
| D-18 | Precision is a profile field, not a constant. H200 needs a documented dequant path for FP4 weights and KV. Do not claim support you cannot build. |
| D-1 | Loopback only this round. No Mooncake, no NIXL, no guessing an RDMA fabric. |
| D-13 | MPK ships as an engine implementation behind the frozen `Engine` seam, proven against the stub contract. No claim that it serves a real model. |
| D-3, D-6, D-12, D-15, D-16 | Open, deferred to the H200 round. Do not block on them. Name them in your report under "waiting on". |

## Rules

- Python 3.12. Use `.venv/bin/python` and `.venv/bin/pytest` in your worktree; create the venv
  from `requirements-server.txt` if it is missing.
- Delete, do not deprecate: no aliases, no dead code, no `# TODO` left behind except `TODO(research)`
  cells that belong to `docs/kernels.md`.
- Every `NotImplementedError("group X")` inside your owned paths must be gone when you report.
- Your acceptance command must exit 0 on this machine, which has no H200 and no CUDA torch.
  Mark GPU-only tests `@pytest.mark.gpu` and skip them by default.
- Commit on your branch in small steps. Do not push.

## Report

Write `docs/reports/group-<X>.md` in your worktree and commit it. It must carry:

1. Tasks done, by ID.
2. Tests added, with the count before and after.
3. Acceptance command and its real exit code and output tail.
4. Files changed, with line counts.
5. `docs/CHANGE-REQUESTS.md` entries, if any.
6. "Waiting on" — the D-n items that blocked anything.
7. The one defect your own tests caught in the skeleton, if there was one.
