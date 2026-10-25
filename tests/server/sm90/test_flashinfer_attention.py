"""SM90 `flashinfer_mla_sparse_sm90`: resolution by capability, and the FlashInfer call contract.

FlashInfer cannot run here (CUDA-only JIT), so a stub `flashinfer.mla` stands in. Its `__init__`,
`plan` and `run` carry the parameter lists of `flashinfer-python==0.7.2.post1` (git `beabf50`,
`flashinfer/mla/_batch_mla/_wrapper.py`), so a renamed or misplaced argument raises `TypeError`,
and `run` computes what FA3 batch MLA computes: no sink, base-e LSE, undefined rows with no pages.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import types

import pytest

from ._support import ROOT


@pytest.fixture(autouse=True)
def runtime_dependencies():
    global torch, PlatformGPU, build_profile, detect_capabilities, platform_facts
    torch = pytest.importorskip("torch")
    from deepinfer.platform import PlatformGPU, build_profile, detect_capabilities, platform_facts


FLASHINFER = "flashinfer_mla_sparse"
KERNEL = "flashinfer_mla_sparse_sm90"


def sm90_profile(present: bool):
    caps = platform_facts("sm90").capabilities | ({FLASHINFER} if present else set())
    return build_profile("sm90", capabilities=caps)


# ---- resolver ---------------------------------------------------------------------------------


def test_sm90_selects_flashinfer_only_with_the_capability():
    present, absent = sm90_profile(True), sm90_profile(False)
    assert present.kernels["attention"] == KERNEL
    assert present.kernels.reason("attention") == f"sm90: family 'deepseek_v4_1' role 'attention' selects {KERNEL!r}"
    assert absent.kernels["attention"] == "torch_sparse_attention"
    assert absent.kernels.reason("attention") == (
        f"sm90: family 'deepseek_v4_1' role 'attention' selects 'torch_sparse_attention'; skipped {KERNEL!r} (lacks {FLASHINFER})"
    )
    # Ordered before the torch fallback, which stays the last option.
    assert [o.kernel for o in present.kernels.options("attention")] == [KERNEL, "torch_sparse_attention"]
    assert "flashinfer_mla_sparse" not in platform_facts("sm90").capabilities


@pytest.mark.parametrize("architecture,kernel", [("sm100", "fused_norm_rope_attn_rope_cast"), ("ascend", "flash_mla")])
def test_other_platforms_ignore_the_capability(architecture, kernel):
    facts = platform_facts(architecture)
    assert build_profile(architecture, capabilities=facts.capabilities | {FLASHINFER}).kernels["attention"] == kernel


def test_unknown_capability_is_rejected():
    with pytest.raises(ValueError, match="unknown capabilities"):
        build_profile("sm90", capabilities={"cuda_runtime", "flashinfer_typo"})


def flashinfer_module(monkeypatch, **symbols):
    package = types.ModuleType("flashinfer")
    mla = types.ModuleType("flashinfer.mla")
    mla.__dict__.update(symbols)
    package.mla = mla
    monkeypatch.setitem(sys.modules, "flashinfer", package)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", mla)
    return mla


def test_detection_needs_the_import_the_symbols_and_cuda_runtime(monkeypatch):
    sm90, ascend = platform_facts("sm90"), platform_facts("ascend")
    monkeypatch.setitem(sys.modules, "flashinfer.mla", None)
    monkeypatch.setitem(sys.modules, "superinfer.kernels.indexer", None)  # triton_indexer is its own capability
    assert detect_capabilities(sm90) == sm90.capabilities
    flashinfer_module(monkeypatch, BatchMLAPagedAttentionWrapper=object)
    assert detect_capabilities(sm90) == sm90.capabilities
    flashinfer_module(monkeypatch, BatchMLAPagedAttentionWrapper=object, MLAPlanMetadata=object)
    assert detect_capabilities(sm90) == sm90.capabilities | {FLASHINFER}
    assert detect_capabilities(ascend) == ascend.capabilities


def test_h200_platform_detects_and_keeps_flashinfer_across_checkpoint(monkeypatch):
    import json

    flashinfer_module(monkeypatch, BatchMLAPagedAttentionWrapper=object, MLAPlanMetadata=object)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    platform = PlatformGPU()
    assert platform.profile.kernels["attention"] == KERNEL
    checkpoint = json.loads((ROOT / "tests/server/sm90/fixtures/checkpoint.json").read_text())
    assert platform.resolve_checkpoint(checkpoint).kernels["attention"] == KERNEL


# ---- call contract ----------------------------------------------------------------------------


class MLAPlanMetadata:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    @classmethod
    def csr(cls, qo_indptr, kv_indptr, kv_indices, kv_len_arr):
        return cls(qo_indptr=qo_indptr, kv_indptr=kv_indptr, kv_indices=kv_indices, kv_len_arr=kv_len_arr)


class BatchMLAPagedAttentionWrapper:
    instances: list = []

    def __init__(self, float_workspace_buffer, use_cuda_graph=False, qo_indptr=None, kv_indptr=None,
                 kv_indices=None, kv_len_arr=None, backend="auto"):
        self.init = dict(float_workspace_buffer=float_workspace_buffer, use_cuda_graph=use_cuda_graph, backend=backend)
        self.plans, self.runs = [], []
        self.instances.append(self)

    def plan(self, qo_indptr=None, kv_indptr=None, kv_indices=None, kv_len_arr=None, num_heads=None,
             head_dim_ckv=None, head_dim_kpe=None, page_size=None, causal=None, sm_scale=None, q_data_type=None,
             kv_data_type=None, use_profiler=False, *, metadata=None, cum_seq_lens_q=None, block_tables=None,
             seq_lens=None, max_q_len=None, query_layout=None, kv_cache_layout=None, lse_mode="none",
             output_dtype=None, output_scale="none", scale_mode="default", skip_softmax=False, enable_pdl=None,
             use_sinks=False):
        bound = {k: v for k, v in locals().items() if k != "self"}
        self.plans.append(bound)

    def run(self, q_nope=None, q_pe=None, ckv_cache=None, kpe_cache=None, out=None, lse=None, return_lse=False,
            profiler_buffer=None, kv_len=None, page_table=None, return_lse_base_on_e=False, o_scale=None, *,
            query=None, kv_cache=None, ckv_scale=None, ckv_scale_arr=None, kpe_scale=None, sinks=None,
            skip_softmax_threshold_scale_factor=None, bmm1_scale=None, bmm2_scale=None):
        self.runs.append({k: v for k, v in locals().items() if k != "self"})
        plan = self.plans[-1]
        meta = plan["metadata"]
        (q, q_pe), (ckv, kpe) = query, kv_cache
        assert q_pe.shape[-1] == kpe.shape[-1] == plan["head_dim_kpe"] == 0
        out = torch.full(q.shape, torch.nan, dtype=q.dtype)
        lse = torch.full(q.shape[:2], torch.inf)
        for row in range(meta.qo_indptr.numel() - 1):
            pages = meta.kv_indices[meta.kv_indptr[row]:meta.kv_indptr[row + 1]].long()
            if pages.numel():
                keys = ckv[pages, 0].float()
                scores = q[row].float() @ keys.T * plan["sm_scale"]
                lse[row] = torch.logsumexp(scores, dim=-1)
                out[row] = (torch.softmax(scores, dim=-1) @ keys).to(q.dtype)
        return out, lse


# The two signatures above, as recorded from flashinfer-python 0.7.2.post1.
RECORDED_PLAN = (
    "(self, qo_indptr=None, kv_indptr=None, kv_indices=None, kv_len_arr=None, num_heads=None, head_dim_ckv=None, "
    "head_dim_kpe=None, page_size=None, causal=None, sm_scale=None, q_data_type=None, kv_data_type=None, "
    "use_profiler=False, *, metadata=None, cum_seq_lens_q=None, block_tables=None, seq_lens=None, max_q_len=None, "
    "query_layout=None, kv_cache_layout=None, lse_mode='none', output_dtype=None, output_scale='none', "
    "scale_mode='default', skip_softmax=False, enable_pdl=None, use_sinks=False)"
)
RECORDED_RUN = (
    "(self, q_nope=None, q_pe=None, ckv_cache=None, kpe_cache=None, out=None, lse=None, return_lse=False, "
    "profiler_buffer=None, kv_len=None, page_table=None, return_lse_base_on_e=False, o_scale=None, *, query=None, "
    "kv_cache=None, ckv_scale=None, ckv_scale_arr=None, kpe_scale=None, sinks=None, "
    "skip_softmax_threshold_scale_factor=None, bmm1_scale=None, bmm2_scale=None)"
)


def test_stub_carries_the_recorded_signatures():
    assert str(inspect.signature(BatchMLAPagedAttentionWrapper.plan)) == RECORDED_PLAN
    assert str(inspect.signature(BatchMLAPagedAttentionWrapper.run)) == RECORDED_RUN


def backend(monkeypatch):
    import deepinfer

    BatchMLAPagedAttentionWrapper.instances = []
    flashinfer_module(monkeypatch, BatchMLAPagedAttentionWrapper=BatchMLAPagedAttentionWrapper, MLAPlanMetadata=MLAPlanMetadata)
    monkeypatch.setitem(sys.modules, "flash_mla", None)
    monkeypatch.setitem(sys.modules, "flash_mla.flash_mla_interface", None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    platform = PlatformGPU()
    platform.profile = sm90_profile(True)
    monkeypatch.setitem(deepinfer.__dict__, "PLATFORM", platform)
    spec = importlib.util.spec_from_file_location("sm90_flashinfer_attention", ROOT / "deepinfer/model_executor/layers/attention_backend.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.FlashMLASchedMeta is object and module.fused_norm_rope_attn_rope_cast is None
    return module


def expected_plan(num_heads, scale):
    return dict(num_heads=num_heads, head_dim_ckv=512, head_dim_kpe=0, page_size=1, causal=False, sm_scale=scale,
                q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, query_layout="split",
                kv_cache_layout="split", lse_mode="basee", use_sinks=False, use_profiler=False, scale_mode="default",
                qo_indptr=None, kv_indptr=None, kv_indices=None, kv_len_arr=None, cum_seq_lens_q=None,
                block_tables=None, seq_lens=None, max_q_len=None, output_dtype=None, output_scale="none",
                skip_softmax=False, enable_pdl=None)


def assert_contract(wrapper, plan, run, *, num_heads, scale, qo, kv_indptr, kv_indices, kv_len, tokens):
    assert wrapper.init["backend"] == "fa3" and wrapper.init["use_cuda_graph"] is False
    workspace = wrapper.init["float_workspace_buffer"]
    assert (workspace.dtype, workspace.numel()) == (torch.uint8, 128 << 20)
    meta = plan.pop("metadata")
    assert plan == expected_plan(num_heads, scale)
    for name, value in dict(qo_indptr=qo, kv_indptr=kv_indptr, kv_indices=kv_indices, kv_len_arr=kv_len).items():
        tensor = getattr(meta, name)
        assert tensor.dtype == torch.int32, name
        assert tensor.tolist() == value, name
    (q_nope, q_pe), (ckv, kpe) = run.pop("query"), run.pop("kv_cache")
    assert q_pe.shape == (len(qo) - 1, num_heads, 0) and ckv.shape == (tokens, 1, 512) and kpe.shape == (tokens, 1, 0)
    assert q_nope.dtype == ckv.dtype == torch.bfloat16
    assert run["return_lse"] is True and run["return_lse_base_on_e"] is True
    assert all(run[k] is None for k in ("sinks", "out", "lse", "kv_len", "page_table", "ckv_scale_arr", "q_nope", "ckv_cache"))


@pytest.mark.parametrize("sink", [False, True])
def test_prefill_contract_and_values(monkeypatch, sink):
    m = backend(monkeypatch)
    sink = torch.tensor([0.0, 1.0]) if sink else None
    q = torch.randn((3, 2, 512), generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    kv = torch.randn((5, 1, 512), generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    indices = torch.tensor([[3, 0, -1], [1, 4, 2], [-1, 7, -1]], dtype=torch.int32)
    lengths = torch.tensor([2, 1, 3], dtype=torch.int32)
    out, lse = m.prefill_attn_varlen_sparse(q, kv, indices, 0.5, attn_sink=sink, index_length=lengths)
    wrapper, = BatchMLAPagedAttentionWrapper.instances
    plan, = wrapper.plans
    run, = wrapper.runs
    # Row 2 has no live page: 7 is past the 5 KV tokens and -1 is masked.
    assert_contract(wrapper, plan, run, num_heads=2, scale=0.5, qo=[0, 1, 2, 3], kv_indptr=[0, 2, 3, 3],
                    kv_indices=[3, 0, 1], kv_len=[2, 1, 0], tokens=5)
    expected, expected_lse = m.torch_sparse_prefill(q, kv, indices, 0.5, sink, lengths)
    torch.testing.assert_close(out, expected)  # bf16 defaults: FA3 rounds once, the sink rescale once more
    torch.testing.assert_close(lse, expected_lse)
    assert torch.isneginf(lse[2]).all() and (out[2] == 0).all()


def make_cache(seed, blocks=3, page=4, exponent=127):
    values = torch.randn((blocks, page, 512), generator=torch.Generator().manual_seed(seed))
    cache = torch.empty((blocks, page, 1, 528), dtype=torch.uint8)
    cache[:, :, 0, :512].copy_(values.to(torch.float8_e4m3fn).view(torch.uint8))
    cache[:, :, 0, 512:].fill_(exponent)
    return cache


def test_decode_contract_with_extra_cache_matches_torch(monkeypatch):
    m = backend(monkeypatch)
    cache, extra = make_cache(2), make_cache(3, exponent=128)
    q = torch.randn((2, 2, 512), generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    idx = torch.tensor([[9, 1, -1], [0, 7, 3]], dtype=torch.int32)
    lengths = torch.tensor([2, 1], dtype=torch.int32)
    extra_idx = torch.tensor([[2, 8], [6, -1]], dtype=torch.int32)
    extra_lengths = torch.tensor([1, 0], dtype=torch.int32)
    sink = torch.tensor([0.5, -0.5])
    args = (q, cache, 512, idx, object(), 0.25)
    kwargs = dict(attn_sink=sink, index_length=lengths, key_cache_extra=extra,
                  indices_in_kvcache_extra=extra_idx, index_length_extra=extra_lengths)
    out, lse = m.decode_mla_mqa_sparse(*args, **kwargs)
    wrapper, = BatchMLAPagedAttentionWrapper.instances
    plan, = wrapper.plans
    run, = wrapper.runs
    # Selected records become bf16 pages [rows x (3 main + 2 extra) slots]; slot = row * 5 + column.
    assert_contract(wrapper, plan, run, num_heads=2, scale=0.25, qo=[0, 1, 2], kv_indptr=[0, 3, 4],
                    kv_indices=[0, 1, 3, 5], kv_len=[3, 1], tokens=10)
    expected, expected_lse = m.torch_sparse_decode(q, cache, idx, 0.25, sink, lengths, extra, extra_idx, extra_lengths, 512)
    torch.testing.assert_close(out, expected)  # bf16 defaults: FA3 rounds once, the sink rescale once more
    torch.testing.assert_close(lse, expected_lse)


def test_captured_decode_keeps_the_torch_path(monkeypatch):
    m = backend(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    q = torch.zeros((1, 2, 512), dtype=torch.bfloat16)
    m.decode_mla_mqa_sparse(q, make_cache(5), 512, torch.tensor([[0, 1]], dtype=torch.int32), object(), 0.5)
    assert BatchMLAPagedAttentionWrapper.instances == []


def test_refusals_and_empty_batch(monkeypatch):
    m = backend(monkeypatch)
    q = torch.zeros((1, 2, 512), dtype=torch.bfloat16)
    idx = torch.zeros((1, 8), dtype=torch.int32)
    with pytest.raises(ValueError, match="before weight permutation"):
        m.prefill_attn_varlen_sparse(q, torch.zeros((1, 1, 512)), idx, 0.5, fused_norm_rope_cast_kwargs={})
    with pytest.raises(ValueError, match="disable FP4 KV"):
        m.decode_mla_mqa_sparse(q, torch.zeros((1, 4, 1, 288), dtype=torch.uint8), 512, idx, object(), 0.5)
    out, lse = m.prefill_attn_varlen_sparse(q[:0], torch.zeros((1, 1, 512), dtype=torch.bfloat16), idx[:0], 0.5)
    assert out.shape == (0, 2, 512) and lse.shape == (0, 2) and BatchMLAPagedAttentionWrapper.instances == []
