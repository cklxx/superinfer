# Audit brief — how much of MPK is real

Repo: `~/projects/superinfer`, `main` at `2cd5b51`. Read-only audit: you write one report file and
change no code. If you must run something, run it; do not "fix" anything.

## Question the owner asked

「检查 mpk 实现程度」 — the owner wants the true implementation depth of the MPK (Mirage Persistent
Kernel) engine, not a summary of the design doc.

## What to establish, each with a number or a file:line

1. What `superinfer/engine/mpk.py` actually implements today: which `Engine` methods are real logic,
   which delegate to a `_DeviceBackend`, and what `_create_backend` does at every branch.
2. Whether anything anywhere calls Mirage. Search the whole repo and the venv for `mirage`, `mpk`,
   `persistent`, `mega_kernel`. Report hit counts, not impressions.
3. What the CPU acceptance actually proves. Read `tests/server/kernels/` and say what the fake
   backend pins down (lifecycle, ordering, error codes) and what it cannot prove.
4. What a real Mirage backend must provide, from Mirage's own API: read the upstream repo
   (`mirage-project/mirage`, branch `mpk`) via `gh api` or a shallow clone under `/tmp`, and list the
   concrete entry points superinfer would call, with file paths.
5. Whether Mirage MPK supports SM90 at all, and whether it supports any of the three target models'
   architectures (MLA, KDA, MoE). Cite what you checked; mark unknown as unknown.
6. The gap list, ordered, each item with a size: files to touch, a rough LOC, and what breaks without it.
7. A verdict line: "MPK 实现程度: X%" is not acceptable on its own. Give the number of Engine
   methods that are real, the number that would need Mirage, and the one measurement on H200 that
   would settle whether MPK is worth keeping in the roadmap.

## Output

`docs/reviews/mpk.md` in this worktree. English, tables where a table is clearer, every claim with a
file:line or a URL. Then commit it on your branch.
