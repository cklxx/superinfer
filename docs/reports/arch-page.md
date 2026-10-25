# Architecture page round — report

Brief: `docs/brief-arch-page.md`. Deliverables:

- `docs/site/index.html`: one file, about 45 KB. Inline CSS, inline SVG plus CSS-drawn diagrams.
  No script, no external font, no network reference.
- `docs/reports/api-review.md`: the route audit.

No source file, route or schema changed. `docs/CHANGE-REQUESTS.md` is untouched. The four proposed
entries are drafted in the review, waiting for sign-off.

## Sections built (in the brief's order)

1. **Global layered view.** One SVG, 10 layers from client to hardware. Each layer shows its entry
   symbol and `path:line`. Four lanes show the flows: request ↓, tokens ↑, cancel ↓, KV P→D (dashed).
   A dashed line marks the process boundary. A loop arrow shows the router recursing into layer 2
   of another instance.
2. **The contract in one table.** The 8 `Engine` members, who calls each one (with `file:line`),
   what every implementation must do, and how Stub, MPK and Router fill it. Then the conformance
   suite and which engines run it.
3. **Local view per layer.** Six CSS-drawn chains: server routes, text pipeline, scheduler/router
   (two tiers), PD, kernel resolution, observability. Each has an "Implements" file and a
   "Pinned by" test directory with its test count.
4. **The three axes.** Two tables:
   - What each axis may read, plus the two declared crossings.
   - A worked `build_profile("sm90")` → `torch_sparse_attention` resolution, with the three
     attention options and the `moe` call-fact example.

   Then a real sm100 / sm90 / ascend comparison for every fact-free role.
5. **What runs where.** Three cards: CPU laptop, local SM89 box, H200. Each has exact commands.
   - The CPU card shows measured results.
   - The SM89 card says **not run yet**, because `docs/verify/` is empty and no `.venv-gpu`
     exists.
   - The H200 card names the resource for each proof.
6. **API audit.** Verdict counts, the 8-row table, answers to the brief's six named questions, and
   the four draft change requests.
7. Added: **Where the numbers come from.** Every figure on the page with its command.

Checked in headless Chromium at 1200 px: `scrollWidth == clientWidth == 1185`, so there is no
horizontal scroll. Both the light default and `prefers-color-scheme: dark` were screenshotted and
inspected.

## Commands run for the numbers

| Number | Command | Result |
|---|---|---|
| routes, modules, tests | `bash scripts/gate.sh` | 44 modules, 8 routes, 724 passed / 72 skipped |
| tests collected | `.venv/bin/python -m pytest tests/server -q --co \| tail -1` | 796 |
| tests per area | same, per `tests/server/<area>` | http 74, text 94, router 39, balance 15, cache 25, disagg 99, kernels 58, ortho 65, observability 25, adapter 75, models 60, sm90 94 |
| test files | `find tests/server -name 'test_*.py' \| wc -l` | 48 |
| superinfer size | `find superinfer -name '*.py' \| wc -l`; `cat $(...) \| wc -l` | 45 files, 6378 lines |
| stubs | `grep -rn "raise NotImplementedError" superinfer --include='*.py' \| wc -l` | 0 |
| `TODO(h200)` | `grep -rn "TODO(h200)" superinfer --include='*.py' \| wc -l` | 6 |
| probe rows | `.venv/bin/python -m superinfer.kernels.probe --summary`; kernel rows split by `probe_rows()` family | `58 kernel rows + 83 role rows`; kernel rows 25 + 18 + 14 + 1 |
| probe statuses | `.venv/bin/python -m superinfer.kernels.probe` | every kernel row `no_device` |
| rows with TODO | `awk '/<!-- kernels:/,/<!-- \/kernels:/' docs/kernels.md \| grep -c TODO` | 15 |
| roles | `grep -E '^\[families\.[a-z0-9_]+\.roles\.' deepinfer/kernels.toml \| cut -d. -f2 \| sort \| uniq -c` | 8 / 16 / 13 |
| options | `grep -c '^\[\[families\..*options\]\]' deepinfer/kernels.toml` | 67 |
| platform columns | `build_profile(p)` for sm100, sm90, ascend: `.precision`, `.cache`, `.kernels.names()` | see page §4 |
| docs in sync | `.venv/bin/python -m superinfer.kernels.render --check` | exit 0 |
| sm90 tests, no torch | `.venv/bin/python -m pytest -q tests/server/sm90` | 28 passed, 66 skipped |

`docs/okr.md` says "19 个 TODO" for the kernel matrix. That 19 is every `TODO` in
`docs/kernels.md`, prose included. Only 15 sit inside the rendered table rows. The page uses 15.

## API audit verdict counts

**keep 6 · merge 0 · remove 0 · move 2**

- move: `GET /server_info` and `POST /cache/flush`, to an optional operator listener (API-CR2).
  Paths and shapes stay the same.
- Field-level findings that need contract changes:
  - API-CR1: `/health` `detail` carries a worker traceback.
  - API-CR3: `disaggregation` is accepted on the two OpenAI bodies.
  - API-CR4: `server/app.py` tests `info.engine == "deepinfer"` to build `disagg_reason`.

## The one place the architecture does not fit its own layers

**Layer 5, router & balance.** The layered order (and the brief) puts it between the tokenizer
manager and the `Engine` seam. The code puts it in two other places:

- `RouterEngine` (`superinfer/router/engine.py:45`) **implements** `Engine`, so it sits behind the
  seam, at the same level as `DeepInferEngine`. Its "device" is layer 2 (`POST /generate`) of other
  instances, so the stack recurses into itself.
- `DPRankPolicy` (`superinfer/balance/policy.py:19`) is called from inside
  `DeepInferEngine.generate` (`superinfer/engine/deepinfer_adapter.py:223`), which is layer 7.

So "router & balance" is a package, not a level. The page draws it at 5, where a request meets
it, and says plainly that the code puts it at 6 and 7. It still works, because the seam is the
only thing either half depends on. But a reader looking for "the routing layer" will not find a
single one.
