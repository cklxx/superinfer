# FACTS report: plan row 4 (`attention` facts)

Brief: `docs/brief-fact-fix-facts.md`. Scope: row 4 of `docs/facts-fix-plan.md` only.

## Decision, from the code

The doc's claim was struck, and `kernels.toml` was not changed. The preferred path (`facts = ["phase"]`) was rejected
because the code gives that fact nothing to choose between:

- Every option in the `attention` role implements both entry points. `prefill_attn_varlen_sparse`
  (`attention_backend.py:237`) and `decode_mla_mqa_sparse` (`attention_backend.py:295`) each have a
  branch for `fused_norm_rope_attn_rope_cast`, `flash_mla`, `flashinfer_mla_sparse_sm90` and
  `torch_sparse_attention`. No option is prefill-only or decode-only, so every `when` the code can
  meet would list both phases, which is the same as no `when`.
- The option is chosen once, at load time, not per call: by the module imports
  (`attention_backend.py:8,15`) and by the Q-weight permutation that the fused option needs
  (`attn.py:91`). Both entry points read the permuted weights, so a per-phase selection that picked
  fused for one phase and not the other would be wrong.
- Declaring the fact would also take `attention` out of `KernelSet.names()` (it lists only roles with
  no facts) and break `kernels["attention"]`. Every current caller depends on those, and in return the
  selection would not change.

The `phase` fact becomes real only when a prefill-only option exists (FlashMLA SM90 sparse prefill,
FM@ba89, ranking §E1). The doc now says so, and keeps the proposed rows as the change that would add
the fact.

Found while reading, out of scope: `attn.py:87-92` turns the fused path off for dense packed-KV
layers on a non-PROMPT engine, and when batch-invariant is set. Those layers then run the
`flash_mla` code while the profile names `fused_norm_rope_attn_rope_cast`. This choice depends on the
engine type and on the layer's shape, not on the call phase, so `phase` alone could not express it.
A second out-of-scope finding is the heading `moe.ep_dispatch: facts ["expert_parallel"] + phase` (GLM). Its bracket
list matches the table, but the `+ phase` part names a fact that no caller produces. It is not in
any plan row.

## Line changed in each document

- `deepinfer/kernels.toml:60` `facts = []` — unchanged (the code agrees with it).
- `docs/kernels-selection.md`: heading `### \`attention\`: facts \`["phase"]\`` became
  `### \`attention\`: no fact`, followed by the one-line reason. Two more edits follow from it: the `phase` row of "Facts no
  caller produces today" no longer names the attention entry points (its old cites `:130,185` were
  stale), and the Summary row for `deepseek_v4_1.attention`.

## Resolver output for both phases

Command: `.venv/bin/python -c '<below>'`

```python
from deepinfer.platform import build_profile
for p in ("sm90", "sm100", "ascend"):
    k = build_profile(p).kernels
    print(p, "options:", [o.kernel for o in k.options("attention")])
    print(" ", k.reason("attention"))
    for phase in ("prefill", "decode"):
        try:
            print(" ", phase, "->", k.select("attention", phase=phase))
        except TypeError as e:
            print(" ", phase, "-> TypeError:", e)
```

```text
sm90 options: ['torch_sparse_attention']
  sm90: family 'deepseek_v4_1' role 'attention' selects 'torch_sparse_attention'; skipped 'flashinfer_mla_sparse_sm90' (lacks flashinfer_mla_sparse)
  prefill -> TypeError: attention: missing facts []; unexpected facts ['phase']
  decode -> TypeError: attention: missing facts []; unexpected facts ['phase']
sm100 options: ['fused_norm_rope_attn_rope_cast', 'flash_mla', 'torch_sparse_attention']
  sm100: family 'deepseek_v4_1' role 'attention' selects 'fused_norm_rope_attn_rope_cast'
  prefill -> TypeError: attention: missing facts []; unexpected facts ['phase']
  decode -> TypeError: attention: missing facts []; unexpected facts ['phase']
ascend options: ['flash_mla', 'torch_sparse_attention']
  ascend: family 'deepseek_v4_1' role 'attention' selects 'flash_mla'
  prefill -> TypeError: attention: missing facts []; unexpected facts ['phase']
  decode -> TypeError: attention: missing facts []; unexpected facts ['phase']
```

Each platform resolves one option, and both entry points run it. The resolver rejects `phase` as an
undeclared fact. If you pass it, you get a `TypeError` instead of a silent default.

## Tests

Added in `tests/server/kernels/test_ranking.py`:

- `test_selection_heading_facts_match_table_facts` parses every `### \`role\`: facts [...]` / `no fact`
  heading in `docs/kernels-selection.md` under its family section. Headings marked `(none today)` are
  proposals and are skipped. For each other heading, it asserts that the stated list equals the role's `facts` in
  `kernels.toml`. It fails on the old doc:
  `docs/kernels-selection.md says deepseek_v4_1.attention facts ['phase']; kernels.toml declares []`.
  It also fails if the table alone gains `facts = ["phase"]`:
  `... says deepseek_v4_1.attention facts []; kernels.toml declares ['phase']`.
- `test_attention_one_option_serves_both_entry_points` checks two things. On every platform, `select("attention")` is the
  option, and `phase=prefill|decode` raises `TypeError`. The four code cites in the doc
  (`attention_backend.py:237`, `:295`, `:8`, `attn.py:91`) must still point at the entry points
  and at the load-time reads.

`pytest -q tests/server/kernels/test_ranking.py`:

```text
7 passed in 0.05s
```

## Gate

`bash scripts/gate.sh`, exit 0:

```text
imported 60 modules
8 routes
kernel test map: 72 option rows, 28 covered, 0 pending, 44 gap; 28 numerics test functions; 0 errors
1157 passed, 224 skipped, 1 warning in 39.38s
```

## Diff

```diff
diff --git a/docs/kernels-selection.md b/docs/kernels-selection.md
index 14445d0..a5d4d6e 100644
--- a/docs/kernels-selection.md
+++ b/docs/kernels-selection.md
@@ -25,7 +25,7 @@ with the evidence section in `docs/kernels-ranking.md` that motivates it.
 
 | Fact | Values | Who would produce it | Needed by |
 |---|---|---|---|
-| `phase` | `"prefill"`, `"decode"` | the two attention entry points (`attention_backend.py:130,185`); the EP layer per forward | `deepseek_v4_1.attention`, GLM `moe.ep_dispatch` |
+| `phase` | `"prefill"`, `"decode"` | the EP layer per forward | GLM `moe.ep_dispatch` |
 | `candidate_dense_ok` | `true`, `false` | indexer: `max_kv_len * 132 <= candidate_width * 2304` (ranking §E4) | `deepseek_v4_1.candidate_index`, `deepseek_v4_1.decode_index` |
 | `spec_tokens` | `0`, `">0"` | the KDA layer, from the spec-decode metadata | GLM `kda.decode`, Kimi `kda.decode_k3` |
 | `kda_heads` | per-GPU head count, e.g. `12, 24, 48, 96` | KDA layer: `num_heads // tp` | GLM `kda.decode`, Kimi `kda.decode_k3` |
@@ -38,11 +38,17 @@ with the evidence section in `docs/kernels-ranking.md` that motivates it.
 
 ## DeepSeek-V4.1
 
-### `attention`: facts `["phase"]`
+### `attention`: no fact
 
-Order: FlashMLA SM90 sparse prefill for prefill; the torch path for decode until the V4.1 decode
-port lands (ranking §E1). After the port, the same FlashMLA build serves both phases and the
-`phase` key goes away.
+No `phase` fact: every option serves both entry points, `prefill_attn_varlen_sparse`
+(`attention_backend.py:237`) and `decode_mla_mqa_sparse` (`attention_backend.py:295`), and the
+option is fixed at load time, by the imports (`attention_backend.py:8`) and the Q-weight permutation
+for the fused option (`attn.py:91`).
+
+Order today: the table's static order per platform. The change that would make `phase` a real fact
+is a prefill-only option: FlashMLA SM90 sparse prefill (FM@ba89, ranking §E1), while V4.1 decode on
+SM90 stays on the torch path until the decode port lands. That option would add, and the role would
+then declare, the fact:
 
 ```toml
 [families.deepseek_v4_1.roles.attention]
@@ -56,9 +62,9 @@ kernel = "torch_sparse_attention"
 platforms = ["sm90", "sm100", "ascend"]
 ```
 
-`attention_backend.py` today branches on `kernels["attention"]` at import time
-(`attention_backend.py:5`). A `phase` fact needs `select("attention", phase=...)` at the two entry
-points instead.
+It also needs `select("attention", phase=...)` at the two entry points instead of
+`kernels["attention"]`. After the decode port, the same FlashMLA build serves both phases and the
+fact goes away again.
 
 ### `absorb_einsum`: no fact
 
@@ -231,7 +237,7 @@ backed by evidence. There is no published comparison at other sizes.
 
 | Role | Deciding fact | Produced today? |
 |---|---|---|
-| `deepseek_v4_1.attention` | `phase` | no |
+| `deepseek_v4_1.attention` | none (static order); `phase` only once a prefill-only option exists | n/a |
 | `deepseek_v4_1.absorb_einsum` | none (static order) | n/a |
 | `deepseek_v4_1.moe` | `Precision.expert_dtype` (`fp4` on SM90) + `mma` | `mma` yes; `expert_dtype="fp4"` on SM90 no |
 | `deepseek_v4_1.candidate_index` | `candidate_dense_ok` | no |
diff --git a/tests/server/kernels/test_ranking.py b/tests/server/kernels/test_ranking.py
index eae2682..a193edc 100644
--- a/tests/server/kernels/test_ranking.py
+++ b/tests/server/kernels/test_ranking.py
@@ -6,6 +6,8 @@ import tomllib
 from collections import Counter
 from pathlib import Path
 
+import pytest
+
 from superinfer.kernels.table import TABLE_PATH
 
 ROOT = Path(__file__).resolve().parents[3]
@@ -98,3 +100,54 @@ def test_selection_names_real_roles():
     named = re.findall(r"^\| `([a-z0-9_]+\.[^`]+)` \|", SELECTION.read_text(), re.M)
     assert named, "selection summary table is missing"
     assert sorted(set(named) - roles) == []
+
+
+SECTIONS = {"DeepSeek-V4.1": "deepseek_v4_1", "GLM-5.3": "glm_5_3", "Kimi-K3": "kimi_k3"}
+HEADING = re.compile(r"^### (?P<roles>`[^:]+`): (?:no fact|facts `(?P<facts>\[[^\]]*\])`)(?P<rest>.*)$")
+
+
+def selection_headings() -> list[tuple[str, str, tuple[str, ...], str]]:
+    """(family, role, stated facts, rest of heading) for every `### role: facts ...` heading."""
+    family, found = None, []
+    for line in SELECTION.read_text().splitlines():
+        if line.startswith("## "):
+            family = SECTIONS.get(line[3:].strip())
+        elif family and (match := HEADING.match(line)):
+            facts = tuple(re.findall(r'"([^"]+)"', match["facts"] or ""))
+            for role in re.findall(r"`([^`]+)`", match["roles"]):
+                found.append((family, role, facts, match["rest"]))
+    return found
+
+
+def test_selection_heading_facts_match_table_facts():
+    with TABLE_PATH.open("rb") as stream:
+        families = tomllib.load(stream)["families"]
+    headings = selection_headings()
+    assert ("deepseek_v4_1", "attention") in {(family, role) for family, role, _, _ in headings}
+    for family, role, facts, rest in headings:
+        if "(none today)" in rest:
+            continue
+        declared = tuple(families[family]["roles"][role].get("facts", []))
+        assert facts == declared, f"docs/kernels-selection.md says {family}.{role} facts {list(facts)}; kernels.toml declares {list(declared)}"
+
+
+def test_attention_one_option_serves_both_entry_points():
+    from deepinfer.platform import build_profile
+
+    for platform in ("sm90", "sm100", "ascend"):
+        kernels = build_profile(platform).kernels
+        assert kernels.select("attention") == kernels["attention"]
+        for phase in ("prefill", "decode"):
+            with pytest.raises(TypeError, match=r"unexpected facts \['phase'\]"):
+                kernels.select("attention", phase=phase)
+    cited = {
+        "attention_backend.py:237": ("deepinfer/model_executor/layers/attention_backend.py", "def prefill_attn_varlen_sparse("),
+        "attention_backend.py:295": ("deepinfer/model_executor/layers/attention_backend.py", "def decode_mla_mqa_sparse("),
+        "attention_backend.py:8": ("deepinfer/model_executor/layers/attention_backend.py", 'kernels["attention"]'),
+        "attn.py:91": ("deepinfer/model_executor/models/v4_modules/attn.py", 'kernels["attention"] == "fused_norm_rope_attn_rope_cast"'),
+    }
+    text = SELECTION.read_text()
+    for cite, (path, token) in cited.items():
+        assert f"`{cite}`" in text, cite
+        line = (ROOT / path).read_text().splitlines()[int(cite.split(":")[1]) - 1]
+        assert token in line, f"{cite} no longer points at {token!r}: {line!r}"
```

On merge into `main` (lead round): kg-attn (`a74d124`) moved the two entry points, so the citations in
`docs/kernels-selection.md` and `test_attention_one_option_serves_both_entry_points` now read
`attention_backend.py:385` (`prefill_attn_varlen_sparse`) and `:443` (`decode_mla_mqa_sparse`). The
ruling stands: both entry points still read the one load-time `kernels["attention"]` (`:409`, `:473`).
