from __future__ import annotations

import json

import pytest

from bench import toxicity
from bench.tox import model as M


@pytest.fixture(scope="module")
def graph() -> M.Graph:
    return M.build_graph("deepseek_v4_1", M.Shape.parse("decode-b1"), context=8192, max_model_len=131072)


def _layers(graph: M.Graph, flag: str) -> list[int]:
    return [layer.idx for layer in graph.layers if getattr(layer, flag)]


def _index_layers(graph: M.Graph, kernel: str, candidates: bool) -> list[M.Layer]:
    """Index-source layers whose decode_index the SM90 kernel table resolves to `kernel`, by candidate input."""
    return [layer for layer in graph.layers if layer.index_source and layer.candidate_consumer == candidates
            and graph.roles[f"decode_index(layer={layer.idx})"] == kernel]


def test_every_call_site_resolves_to_its_anchor(graph):
    # Derives nothing: the anchors live in bench/tox/model.py and follow index_attn.py's decode dispatch.
    sites = {op.site for op in graph.ops}
    for site in sites:
        text = (M.REPO / site.path).read_text().splitlines()[site.line() - 1]
        assert site.anchor in text, site


def test_v41_topology_from_the_real_config(graph):
    ratios = [layer.ratio for layer in graph.layers]
    assert (ratios.count(0), ratios.count(2), ratios.count(1)) == (2, 18, 20)
    assert _layers(graph, "kv_source") == [2, 8, 14, 20]
    assert _layers(graph, "index_source") == [2, 8, 14, 20, 24, 28, 32, 36]
    assert _layers(graph, "index_k_source") == [2, 8, 14, 20]
    assert _layers(graph, "candidate_source") == [20]
    assert _layers(graph, "candidate_consumer") == [24, 28, 32, 36]
    assert _layers(graph, "engram") == [1, 14]
    assert _layers(graph, "yoco_consumer") == list(range(20, 40))


def test_sm90_decode_index_falls_back_on_128_token_index_pages(graph):
    # C2 index pages are 64 tokens (the DeepGEMM SM90 paged kernel's block_kv); C1 pages are 128.
    picks = {layer.idx: M._decode_index(layer) for layer in graph.layers if layer.index_source}
    assert {i for i, k in picks.items() if k == M.DECODE_INDEX_PAGED} == {2, 8, 14}
    assert {i for i, k in picks.items() if k == M.DECODE_INDEX_TORCH} == {20, 24, 28, 32, 36}


def test_the_kernel_table_still_selects_the_modelled_sm90_roles(graph):
    assert graph.roles["mhc"] == "tile_kernels.mhc"
    assert graph.roles["attention"] == "torch_sparse_attention"


def test_calls_and_launches_per_step(graph):
    # The indexer call counts derive from the per-layer decode_index the kernel table resolves (graph.roles), and
    # the step's launch total is the source-read launches plus the torch fallbacks' per-call counts on those layers.
    rows = {row["key"]: row for row in M.estimate_rows(graph, M.TARGET_BW["h200"])}
    dense = _index_layers(graph, M.DECODE_INDEX_TORCH, candidates=False)
    candidate = _index_layers(graph, M.DECODE_INDEX_TORCH, candidates=True)
    paged = _index_layers(graph, M.DECODE_INDEX_PAGED, candidates=False)
    calls = {key: rows[key]["calls"] if key in rows else 0
             for key in ("index.torch_logits_dense", "index.torch_logits_candidate", "index.paged_logits")}
    # The first sub-layer of layer 0 expands instead of posting; every other sub-layer posts once.
    assert rows["mhc.post"]["calls"] == 79
    assert all(rows[k]["calls"] == 80 for k in ("mhc.apply_mix", "mhc.prenorm_gemm", "mhc.reduce_rmsnorm",
                                                "mhc.split_mixes", "mhc.sinkhorn", "norm.sublayer"))
    assert rows["attn.torch_sparse_decode"]["launches"] == 38 * 63 + 2 * 42
    assert calls == {"index.torch_logits_dense": len(dense), "index.torch_logits_candidate": len(candidate),
                     "index.paged_logits": len(paged)}
    assert all(rows[key]["torch_fallback"] for key in ("index.torch_logits_dense", "index.torch_logits_candidate")
               if key in rows)
    assert rows["attn.index_weights_cast"]["calls"] == 3  # FP32 projection output only on C2
    # 3930 launches outside the decode logits; paged DeepGEMM is one launch, torch 31 per 8-row chunk (decode-b1).
    assert sum(row["launches"] for row in rows.values()) == 3930 + len(paged) + 31 * (len(dense) + len(candidate))
    assert abs(sum(row["est_share"] for row in rows.values()) - 1) < 1e-9


def test_dense_torch_indexer_scales_with_max_model_len_not_context(graph):
    # Whether a dense torch row exists derives from the resolved decode_index; when it does, its bytes follow the
    # block table (max_model_len), not the live context.
    def dense_bytes(max_len: int, context: int = 8192) -> int | None:
        g = M.build_graph("deepseek_v4_1", M.Shape.parse("decode-b1"), context=context, max_model_len=max_len)
        return next((r["bytes"] for r in M.estimate_rows(g, 1.0) if r["key"] == "index.torch_logits_dense"), None)

    if not _index_layers(graph, M.DECODE_INDEX_TORCH, candidates=False):
        assert dense_bytes(1 << 17) is None
        return
    assert dense_bytes(1 << 20) == 8 * dense_bytes(1 << 17)
    assert dense_bytes(1 << 17, context=1 << 16) == dense_bytes(1 << 17)


def test_routed_expert_bytes_follow_the_touched_experts():
    # Derives the touched-expert count from Dims (uniform routing over the rank's 384 / 8 experts); unchanged.
    def up_bytes(shape: str) -> int:
        g = M.build_graph("deepseek_v4_1", M.Shape.parse(shape), context=8192, max_model_len=131072)
        return next(r for r in M.estimate_rows(g, 1.0) if r["key"] == "moe.up")["bytes"]

    touched = {s: M.build_graph("deepseek_v4_1", M.Shape.parse(s), 8192, 131072).dims.experts_touched
               for s in ("decode-b1", "decode-b1-q6", "decode-b32")}
    assert touched == {"decode-b1": 6, "decode-b1-q6": 26, "decode-b32": 47}  # of 384 / 8 local experts
    assert up_bytes("decode-b32") > 7 * up_bytes("decode-b1")


@pytest.mark.parametrize("name, batch, q", [("decode-b1", 1, 1), ("decode-b32", 32, 1), ("decode-b1-q6", 1, 6)])
def test_shape_parse(name, batch, q):
    shape = M.Shape.parse(name)
    assert (shape.batch, shape.q_per_seq, shape.tokens) == (batch, q, batch * q)


@pytest.mark.parametrize("name", ["prefill-b1", "decode-1", "decode-b0", "decode-b1-x6", "decode-b1-q6-z"])
def test_shape_parse_rejects(name):
    with pytest.raises(ValueError, match="decode-b<batch>"):
        M.Shape.parse(name)


def test_unmodelled_family_is_refused():
    with pytest.raises(ValueError, match="only \\['deepseek_v4_1'\\]"):
        M.build_graph("glm_5_3", M.Shape.parse("decode-b1"), 8192, 131072)


def test_context_beyond_max_model_len_is_refused():
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        M.build_graph("deepseek_v4_1", M.Shape.parse("decode-b1"), 8192, 4096)


def test_static_cli_writes_the_artifact(graph, tmp_path, capsys):
    # The artifact's roles derive from the SM90 kernel table (sm90_kernels().names()) plus the per-layer decode_index.
    assert toxicity.main(["--static", "--shape", "decode-b1", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "| # | kernel | site |" in out and "torch_sparse_decode [torch]" in out
    artifact = json.loads((tmp_path / "deepseek_v4_1-decode-b1.json").read_text())
    assert artifact["mode"] == "static" and artifact["device"] is None
    assert artifact["roles"] == graph.roles
    assert M.sm90_kernels().names().items() <= artifact["roles"].items()
    assert [r["est_ms"] for r in artifact["rows"]] == sorted((r["est_ms"] for r in artifact["rows"]), reverse=True)
    assert all(":" in r["site"] for r in artifact["rows"])


def test_in_tree_torch_fallbacks_load_without_vendor_packages():
    torch = pytest.importorskip("torch")
    from bench.tox.device import source_functions

    fns = source_functions("deepinfer/model_executor/layers/attention_backend.py", "_sparse_attention_selected",
                           "_selected_cache_tokens", "torch_sparse_decode")
    cache = torch.zeros(2, 4, 1, 528, dtype=torch.uint8)
    cache[..., 512:] = 127  # scale 2^0
    q = torch.zeros(1, 2, 512, dtype=torch.bfloat16)
    out, lse = fns["torch_sparse_decode"](q, cache, torch.tensor([[0, 1, -1]], dtype=torch.int32), 1.0, None, None,
                                          None, None, None, 512)
    assert out.shape == (1, 2, 512) and torch.isfinite(lse).all()


def test_truncated_fixture_keeps_the_first_layers():
    g = M.build_graph("deepseek_v4_1", M.Shape.parse("decode-b1"), 8192, 131072, num_layers=6)
    assert [layer.idx for layer in g.layers] == list(range(6))
    with pytest.raises(ValueError, match="has 40 layers"):
        M.build_graph("deepseek_v4_1", M.Shape.parse("decode-b1"), 8192, 131072, num_layers=41)
