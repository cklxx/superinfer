"""docs/kernels-ranking.md stays one row per kernels.toml role, in tier order, with sourced classes."""
from __future__ import annotations

import re
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from superinfer.kernels.table import TABLE_PATH

ROOT = Path(__file__).resolve().parents[3]
RANKING = ROOT / "docs" / "kernels-ranking.md"
SELECTION = ROOT / "docs" / "kernels-selection.md"
REPORT = ROOT / "docs" / "reports" / "kernels-ranking.md"

DELTAS = ("equal", "better", "not-ported")
CALLABLE = ("yes", "needs a vendored adapter", "needs a new kernel")
COLUMNS = ("#", "tier", "family", "role", "today", "best", "source", "delta", "callable", "take")
COMMIT = re.compile(r"`[0-9a-f]{7,40}`")
FAMILY_NAMES = {"deepseek_v4_1": "DeepSeek-V4.1", "glm_5_3": "GLM-5.3", "kimi_k3": "Kimi-K3"}


def table_roles() -> list[tuple[str, str]]:
    with TABLE_PATH.open("rb") as stream:
        families = tomllib.load(stream)["families"]
    return [(family, role) for family, spec in families.items() for role in spec.get("roles", {})]


def ranking_rows() -> list[dict[str, str]]:
    rows = []
    for line in RANKING.read_text().splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| ") and cells[0].isdigit():
            assert len(cells) == len(COLUMNS), f"ranking row has {len(cells)} cells, expected {len(COLUMNS)}: {line}"
            row = dict(zip(COLUMNS, cells))
            row["role"] = row["role"].strip("`")
            rows.append(row)
    return rows


def count_table(text: str, labels: tuple[str, ...]) -> dict[str, int]:
    found = {}
    for label in labels:
        match = re.search(rf"^\| {re.escape(label)} \| (\d+) \|$", text, re.M)
        assert match, f"no `| {label} | N |` count row"
        found[label] = int(match.group(1))
    return found


def test_every_role_exactly_once():
    rows = ranking_rows()
    ranked = Counter((row["family"], row["role"]) for row in rows)
    assert [key for key, n in ranked.items() if n > 1] == []
    assert set(ranked) == set(table_roles()), (
        f"missing {sorted(set(table_roles()) - set(ranked))}; unknown {sorted(set(ranked) - set(table_roles()))}"
    )
    assert [int(row["#"]) for row in rows] == list(range(1, len(rows) + 1))


def test_vocabulary_and_evidence():
    for row in ranking_rows():
        where = f"{row['family']}.{row['role']}"
        assert row["delta"] in DELTAS, where
        assert row["callable"] in CALLABLE, where
        assert COMMIT.search(row["source"]) or "@" in row["source"], f"{where}: source names no commit"
        if row["delta"] == "better":
            assert "https://" in row["take"], f"{where}: `better` needs a source URL"
            assert "[P]" in row["take"] or "[F]" in row["take"], f"{where}: `better` needs [P] or [F]"
        if row["delta"] == "not-ported":
            assert "absence" in row["source"].lower(), f"{where}: `not-ported` must name the file proving the absence"
            assert row["callable"] != "yes", where


def test_tier_order():
    rows = ranking_rows()
    tiers = [int(row["tier"]) for row in rows]
    assert tiers == sorted(tiers)
    assert [(row["family"], row["role"]) for row in rows if row["tier"] == "1"] == [
        ("deepseek_v4_1", "attention"), ("deepseek_v4_1", "absorb_einsum"),
    ]
    assert all("moe" in row["role"] for row in rows if row["tier"] == "2")
    assert {row["role"] for row in rows if row["family"] == "deepseek_v4_1" and row["tier"] == "3"} == {
        "index", "candidate_index", "decode_index",
    }


def test_counts_match_rows():
    rows = ranking_rows()
    deltas = Counter(row["delta"] for row in rows)
    answers = Counter(row["callable"] for row in rows)
    for path in (RANKING, REPORT):
        text = path.read_text()
        assert count_table(text, DELTAS) == {label: deltas[label] for label in DELTAS}, path.name
        assert count_table(text, CALLABLE) == {label: answers[label] for label in CALLABLE}, path.name


def test_selection_names_real_roles():
    roles = {f"{family}.{role}" for family, role in table_roles()}
    named = re.findall(r"^\| `([a-z0-9_]+\.[^`]+)` \|", SELECTION.read_text(), re.M)
    assert named, "selection summary table is missing"
    assert sorted(set(named) - roles) == []


SECTIONS = {"DeepSeek-V4.1": "deepseek_v4_1", "GLM-5.3": "glm_5_3", "Kimi-K3": "kimi_k3"}
HEADING = re.compile(r"^### (?P<roles>`[^:]+`): (?:no fact|facts `(?P<facts>\[[^\]]*\])`)(?P<rest>.*)$")


def selection_headings() -> list[tuple[str, str, tuple[str, ...], str]]:
    """(family, role, stated facts, rest of heading) for every `### role: facts ...` heading."""
    family, found = None, []
    for line in SELECTION.read_text().splitlines():
        if line.startswith("## "):
            family = SECTIONS.get(line[3:].strip())
        elif family and (match := HEADING.match(line)):
            facts = tuple(re.findall(r'"([^"]+)"', match["facts"] or ""))
            for role in re.findall(r"`([^`]+)`", match["roles"]):
                found.append((family, role, facts, match["rest"]))
    return found


def test_selection_heading_facts_match_table_facts():
    with TABLE_PATH.open("rb") as stream:
        families = tomllib.load(stream)["families"]
    headings = selection_headings()
    assert ("deepseek_v4_1", "attention") in {(family, role) for family, role, _, _ in headings}
    for family, role, facts, rest in headings:
        if "(none today)" in rest:
            continue
        declared = tuple(families[family]["roles"][role].get("facts", []))
        assert facts == declared, f"docs/kernels-selection.md says {family}.{role} facts {list(facts)}; kernels.toml declares {list(declared)}"


def test_attention_one_option_serves_both_entry_points():
    from deepinfer.platform import build_profile

    for platform in ("sm90", "sm100", "ascend"):
        kernels = build_profile(platform).kernels
        assert kernels.select("attention") == kernels["attention"]
        for phase in ("prefill", "decode"):
            with pytest.raises(TypeError, match=r"unexpected facts \['phase'\]"):
                kernels.select("attention", phase=phase)
    cited = {
        "attention_backend.py:385": ("deepinfer/model_executor/layers/attention_backend.py", "def prefill_attn_varlen_sparse("),
        "attention_backend.py:443": ("deepinfer/model_executor/layers/attention_backend.py", "def decode_mla_mqa_sparse("),
        "attention_backend.py:8": ("deepinfer/model_executor/layers/attention_backend.py", 'kernels["attention"]'),
        "attn.py:91": ("deepinfer/model_executor/models/v4_modules/attn.py", 'kernels["attention"] == "fused_norm_rope_attn_rope_cast"'),
    }
    text = SELECTION.read_text()
    for cite, (path, token) in cited.items():
        assert f"`{cite}`" in text, cite
        line = (ROOT / path).read_text().splitlines()[int(cite.split(":")[1]) - 1]
        assert token in line, f"{cite} no longer points at {token!r}: {line!r}"


def test_header_counts_match_table():
    per_family = Counter(family for family, _ in table_roles())
    expected = f"({sum(per_family.values())} roles: " + ", ".join(
        f"{FAMILY_NAMES[family]} {n}" for family, n in per_family.items()) + ")"
    header = re.search(r"^One row per role in `deepinfer/kernels.toml` (\(.*?\))\.$", RANKING.read_text(), re.M)
    assert header, "ranking header line is missing"
    assert header.group(1) == expected
    callable_now = sum(row["callable"] == "yes" for row in ranking_rows())
    for path in (RANKING, REPORT):
        text = path.read_text()
        assert {int(n) for n in re.findall(r"\((\d+) roles", text)} == {len(table_roles())}, path.name
        for yes, total in re.findall(r"\*\*(\d+) of (\d+) roles\*\*", text):
            assert (int(yes), int(total)) == (callable_now, len(table_roles())), path.name
