# Audit brief — SM90 optimization coverage against the inventory

Repo: `~/projects/superinfer`, `main` after the audit merges. Read-only audit plus one report file.

## Question the owner asked

「分析搜索 nv sm90 显卡已知优化看是否都做到位了」 — the known H200/SM90 optimizations exist on paper;
he wants to know which ones this stack already has, and which it silently lacks.

## Inputs

- `docs/research/research-sm90-opts.md` — the 27-row inventory, each row carrying the technique, its
  source URL, the open-source location of the implementation, an SM90-vs-generic flag and a
  reachability column.
- This repo: `deepinfer/` (the engine), `superinfer/` (the serving layer), `vendor/` submodule pins,
  `examples/`, `doc/`, `README.md`, `docs/kernels.md`, `docs/reviews/mpk.md`,
  `docs/reviews/pd-logging.md`.

## What to produce

One table row per inventory row, with these columns:

| # | technique | status (有 / 半 / 无) | how it is reached here (env flag, config field, code path, or "not at all") | evidence file:line | who must change it (us / kernel library / needs H200 to decide) |

Rules for grading:
- 有 only when the code path is reachable from `superinfer` or `deepinfer` today, and you can name
  the flag or function. A vendor submodule containing the kernel is NOT 有 unless the engine calls it.
- 半 when the kernel exists but the wiring is partial, the default is off, or a Python-side
  workaround defeats it (e.g. a per-step D2H sync that breaks graph capture).
- 无 when absent.
- Evidence is `path:line`. Search the engine, not the vendor READMEs, and search environment flags
  too: `grep -rn "DEEPINFER_" deepinfer/ | head -50` lists the switches this engine exposes.

Then, in this order:

1. **The five gaps that cost the most on H200**, each with the number from the inventory and what it
   would take here: files, rough LOC, and whether it is an engine change or a kernel-library change.
2. **The ones we already have and should not touch** — so the owner does not pay for them twice.
3. **The ones that need an H200 measurement to decide**, each with the exact measurement and its
   cost in GPU-minutes.
4. **Contradictions**: any place the inventory and this repo disagree, stated plainly, with which
   side you believe and why.
5. A final line: of the 27, how many are 有 / 半 / 无.

## Output

`docs/reviews/sm90-gaps.md`, English, tables, every claim with file:line or URL. Commit it on your
branch. Change no code.
