# Lead round — K1 criterion, five merges

Brief: `/tmp/lead-prompt.txt`. Tree: `main` from `71e5337` to `a9ef041`. Shared `.venv` (no torch). No
workers were dispatched: the merges were sequential and each conflict needed the previous merge's tree.
`count changed` is the `bash scripts/gate.sh` pytest line before → after the step; baseline at `71e5337` is
`1284 passed, 279 skipped`. After the last merge the gate ran three times, all exit 0:
`1358 passed, 280 skipped` each time (`/tmp/gate-{1,2,3}.log`).

| Item | Owner | Commit | Proving command | Count changed |
|---|---|---|---|---|
| K1 reworded: declaring the top non-torch option's capabilities picks it; without them torch is the reported last resort. File: `tests/server/kernels/test_k1_capabilities.py`, `docs/boot-gate-kernel.md` K1 (the old 0-torch probe check moves to K7) | lead (K1) | `1a3d340` | `pytest -q -s tests/server/kernels/test_k1_capabilities.py` → `K1: 83 role rows checked, 2 torch last resorts without their capability (sm90/deepseek_v4_1/attention{} sm90/deepseek_v4_1/candidate_index{}), 2 fact combinations rejected`, `1 passed`. Fails if torch is ordered ahead of `flashinfer_mla_sparse_sm90`, or if that option is deleted. | 1284 → 1285 passed |
| Fact-fix row 6: `scripts/check_vocabulary.py` in the gate. On merge, the `docs/reports/fact-lint.md` known block was regenerated for 16 violations that landed on main while the branch was open. No rule was changed. | LINT | `c3a200c` | `bash scripts/gate.sh` → `VOCABULARY: 0 new beyond docs/reports/fact-lint.md` | 1285 → 1285; known violations 230 → 246 |
| Fact-fix row 4: `docs/kernels-selection.md` strikes the attention `phase` claim. Its citations were repointed to `attention_backend.py:385/:443`, since kg-attn had moved the entry points. | FACTS | merge content in `e1b9ea4` (see below), fixes in `dd9327c` | `pytest -q tests/server/kernels/test_ranking.py` | 1285 → 1287 |
| Fact-fix rows 1/2/3/5. `superinfer/kernels/probe.py` keeps `--platform/--require-role-table/--json` and adds `--summary`. `tests/server/test_verdicts.py` and `scripts/check_vocabulary.py` now share one quote-the-ban set and scan tracked files only. `docs/okr.md:219` now says "39 roles", not "39 role rows". | DOCNUM | `693552b` | `pytest -q tests/server/kernels/test_probe.py tests/server/test_verdicts.py tests/server/test_engine_status.py` | 1287 → 1297; known violations 246 → 217 (`go` 24 → 0) |
| Eight priced H200 experiments, `lab/check_experiments.py`. `bench/tox/model.py` keeps main's anchors and the `DECODE_INDEX_TORCH` guard. `m_fusion`/`m_precision.yaml` gain `index_topk: {candidates: false}`. 21 new lab symbols are declared `hide` in `docs/interface-surface.yaml` and the census (precedent `1576e6b`). | CX-EXPTS | `d942155` | `pytest -q tests/server/lab tests/server/test_interface_freeze.py` | 1297 → 1337 |
| Vendored Mirage MPK runtime (`superinfer/engine/_mirage.py`). `ENGINE_STATUS` keeps mpk at `no backend` and now names the real missing piece, "verified Mirage MPK model adapter for model family". `docs/vocabulary.md` `MPKEngine` row updated. Four banned-word uses in `docs/reports/mpk-vendor.md` reworded (test double, placeholder). The two `model-family` hits are handed over pending CR-MPKVENDOR-1. | MPKVENDOR | merge content in `591b6cf` (see below), fixes in `a9ef041` | `pytest -q tests/server/test_engine_status.py tests/server/kernels/test_mpk.py` | 1337 → 1358 passed, 279 → 280 skipped; known violations 217 → 219 |

Attribution defect, not rewritten: while the facts and mpk-vendor merges were staged in the main checkout,
another session committed the shared index under its own messages. `e1b9ea4` ("Scope: V4.1 only…") holds the
FACTS merge plus the `docs/okr.md` scope change. `591b6cf` ("Add V41MOE brief…") holds the MPKVENDOR merge plus
`docs/brief-v41-moe.md`. Each of those commits mixes two owners. `dd9327c` and `a9ef041` therefore hold only the
lead's conflict fixes. `main` was not rewritten because the other session is still committing to it.

Scope note: `e1b9ea4` says the gate judges V4.1 only. The K1 test loops every family as the brief asks.
GLM-5.3 and Kimi-K3 rows pass today. If one starts failing, narrow the loop to `deepseek_v4_1` rather than
deleting the check.
