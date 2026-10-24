# superinfer — orthogonality round: o55 leads, codex workers implement

You are the lead. You design, you freeze the interfaces, you dispatch codex workers, you integrate,
you prove it with the gate. You already wrote round 1 in this repo, so read your own docs first.

Repo `~/projects/superinfer`, `main`. Read `docs/server-architecture.md`, `docs/internal-api.md`,
`docs/kernels.md`, `docs/reviews/sm90-gaps.md`, `docs/reports/group-SM90.md`,
`docs/reports/group-LOG.md`, `docs/reports/group-PD.md`.

## The defect the owner named

He asked: 「每一个抽象层次都能对齐独立正交吗」. The answer is no, in three measured places:

1. `PrecisionProfile` (`deepinfer/platform.py:21`) is one object carrying four axes at once —
   dtype/scale granularity, kernel name selection, cache format, and platform. Eleven `deepinfer/`
   modules read it (`mlp.py` 6 refs, `attn.py` 5, `weights.py` 5, `index_attn.py` 4, `linear.py` 3,
   `attention_backend.py` 3, `deepseek.py` 2, `cache_engine.py`, `hc.py`, `engram.py`,
   `model_metadata_utils.py`).
2. Kernel names have three sources of truth: `deepinfer/platform.py` `kernel_names()`,
   `superinfer/models/ports/h200.py`, and the 56 rows of `docs/kernels.md`. They can drift, and
   nothing fails when they do.
3. Model family (`superinfer/models/registry.py`), precision and kernel choice meet at hardcoded
   strings instead of a declared crossing.

What IS already orthogonal and must stay so: only `superinfer/models/ports/worker.py` imports
`deepinfer` in the whole serving layer, and `tests/server/test_engine_seam.py` enforces it.

## The target shape (this is the design brief, not a line-by-line order)

Three orthogonal value objects and one data source:

- `Precision`: dtype, scale granularity, packed-vs-fp32 scales, dequant-on-load policy.
- `KernelSet`: the name table, resolved per (platform, family, precision) — no booleans like
  `mega_gate`, no `if is_gpu` anywhere.
- `CacheFormat`: block bytes, page size, index cache width.
- `Profile = (Precision, KernelSet, CacheFormat)`, built by one pure function of
  `platform × family × checkpoint` facts. A platform that cannot satisfy a combination must fail at
  construction with a message that names the missing capability.

One machine-readable source for kernels, e.g. `superinfer/kernels/h200.toml` (or your better
choice): runtime resolution, `python -m superinfer.kernels.probe`, and a renderer for
`docs/kernels.md` all read it. Add a test that fails when a name appears in code that is absent from
the table, and when the table row count and probe row count diverge.

Orthogonality is proven, not asserted: for each axis, a test that changes only that axis and shows
the other two outputs are unchanged.

## Constraints

- `deepinfer/` edits allowed only within the D-19 allowlist (see `docs/brief-sm90.md`); anything else
  needs `docs/CHANGE-REQUESTS.md`.
- SM100 behaviour must be bit-identical in intent and pinned by tests; the 28 `tests/server/sm90`
  tests and the 56-row probe are your regression pins.
- `scripts/gate.sh` green at every commit. No performance claims.
- No new dependency. Python 3.12, no GPU.

## How to run this round

1. Write `docs/ortho.md`: the three axes, the crossing table, the data source schema, and the
   migration order. Freeze the new signatures in it before anyone codes.
2. Cut a worktree per group and write `docs/brief-ortho-<X>.md` for each. Suggested split, yours to
   change: ORT-A value objects + construction; ORT-B kernel data source + probe + docs renderer;
   ORT-C migrate the 11 `deepinfer/` consumers off the god object. Each brief carries owned paths,
   must-not-touch, and its own acceptance command.
3. Dispatch each worker with `codex exec` in its own tmux window, using
   `scripts/launch-group.sh <GROUP> <worktree> <brief>`.
4. Integrate in dependency order yourself, run the gate after each merge, resolve
   `docs/CHANGE-REQUESTS.md` add/add conflicts by keeping both sides.
5. Stop when `main` is green and `docs/ortho.md` matches the code.

## Report

`docs/reports/ortho.md`: the axis table, what moved where with line counts, the three drift tests you
added, gate output before and after, and every place where a clean axis was impossible — with the
line of code that forces it.
