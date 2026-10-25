"""CPU contract tests for graph-captured SM90 FlashInfer decode, without CUDA or FlashInfer.

The wrapper signatures copy FlashInfer 0.7.2.post1. Its graph execution double reads the FA3
work schedule, including split requests, rather than the live kv_len_arr (which FA3 ignores).
This validates adapter dispatch and schedule writes, not actual CUDA capture or FA3 numerics.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import types

import pytest

from ..kernels.numerics._fixture import Tolerance
from ._support import ROOT


KERNEL = "flashinfer_mla_sparse_sm90"
TOLERANCES = {
    ("attention.decode.graph", KERNEL): Tolerance(
        2 * 2**-8, "bf16 output rounds once in the FA3 double and again after the float32 sink rescale"
    ),
    ("attention.decode.graph.lse", KERNEL): Tolerance(
        2e-6, "the independent float32 score and logsumexp reductions may differ by a few float32 ulps"
    ),
}


class _MLAPlanMetadata:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    @classmethod
    def csr(cls, qo_indptr, kv_indptr, kv_indices, kv_len_arr):
        return cls(qo_indptr=qo_indptr, kv_indptr=kv_indptr, kv_indices=kv_indices, kv_len_arr=kv_len_arr)


class _BatchMLAPagedAttentionWrapper:
    instances: list = []

    def __init__(self, float_workspace_buffer, use_cuda_graph=False, qo_indptr=None, kv_indptr=None,
                 kv_indices=None, kv_len_arr=None, backend="auto"):
        self.init = dict(float_workspace_buffer=float_workspace_buffer, use_cuda_graph=use_cuda_graph, backend=backend)
        self.buffers = dict(qo_indptr=qo_indptr, kv_indptr=kv_indptr, kv_indices=kv_indices, kv_len_arr=kv_len_arr)
        self.plans, self.runs = [], []
        self.instances.append(self)

    def plan(self, qo_indptr=None, kv_indptr=None, kv_indices=None, kv_len_arr=None, num_heads=None,
             head_dim_ckv=None, head_dim_kpe=None, page_size=None, causal=None, sm_scale=None, q_data_type=None,
             kv_data_type=None, use_profiler=False, *, metadata=None, cum_seq_lens_q=None, block_tables=None,
             seq_lens=None, max_q_len=None, query_layout=None, kv_cache_layout=None, lse_mode="none",
             output_dtype=None, output_scale="none", scale_mode="default", skip_softmax=False, enable_pdl=None,
             use_sinks=False):
        assert not torch.cuda.is_current_stream_capturing(), "host FlashInfer plan called during capture"
        self.plans.append({k: v for k, v in locals().items() if k != "self"})
        if not self.init["use_cuda_graph"]:
            return
        rows = metadata.qo_indptr.numel() - 1
        width = int(metadata.kv_len_arr[0])
        self.active_works = rows * 2
        self.max_works = self.active_works + 3
        # The unused allocation contains impossible row ids; only the work_indptr count is live.
        workspace = torch.full((4 + 4 * self.max_works + 3,), 2**30, dtype=torch.int32)
        self._int_workspace_buffer = workspace.view(torch.uint8)
        self._planned_backend = types.SimpleNamespace(_int_workspace_buffer=self._int_workspace_buffer)
        self._plan_info = [0] * 18
        self._plan_info[1] = 2  # num_blks_y; work_indptr contains num_blks_y + 1 entries
        for field, position in ((2, 4), (3, 4 + self.max_works),
                                (13, 4 + 2 * self.max_works), (14, 4 + 3 * self.max_works),
                                (15, 4 + 4 * self.max_works)):
            self._plan_info[field] = position * 4
        q_offsets = self._view(2)
        kv_offsets = self._view(3)
        starts, ends = self._view(13), self._view(14)
        for row in range(rows):
            midpoint = max(1, width // 2)
            q_offsets[2 * row:2 * row + 2] = row
            kv_offsets[2 * row:2 * row + 2] = row * width
            starts[2 * row:2 * row + 2] = torch.tensor([0, midpoint])
            ends[2 * row:2 * row + 2] = torch.tensor([midpoint, width])
        self._view(15, 3).copy_(torch.tensor([0, rows, self.active_works]))
        self.original_ends = ends.clone()
        # Simulate FlashInfer copying CPU metadata into constructor-owned persistent GPU buffers.
        for name, tensor in self.buffers.items():
            tensor.copy_(getattr(metadata, name))

    def run(self, q_nope=None, q_pe=None, ckv_cache=None, kpe_cache=None, out=None, lse=None, return_lse=False,
            profiler_buffer=None, kv_len=None, page_table=None, return_lse_base_on_e=False, o_scale=None, *,
            query=None, kv_cache=None, ckv_scale=None, ckv_scale_arr=None, kpe_scale=None, sinks=None,
            skip_softmax_threshold_scale_factor=None, bmm1_scale=None, bmm2_scale=None):
        self.runs.append({k: v for k, v in locals().items() if k != "self"})
        plan = self.plans[-1]
        (q, pe), (ckv, kpe) = query, kv_cache
        assert pe.shape[-1] == kpe.shape[-1] == plan["head_dim_kpe"] == 0
        assert return_lse and return_lse_base_on_e and sinks is None
        output = torch.full_like(q, torch.nan)
        result_lse = torch.full(q.shape[:2], torch.inf, dtype=torch.float32)
        pages_by_row = [[] for _ in range(q.shape[0])]
        if self.init["use_cuda_graph"]:
            assert ((self.buffers["kv_indices"] >= 0) & (self.buffers["kv_indices"] < ckv.shape[0])).all()
            active = int(self._view(15, 3)[self._plan_info[1]])
            for work in range(active):
                row = int(self._view(2)[work])
                base = int(self._view(3)[work])
                start, end = int(self._view(13)[work]), int(self._view(14)[work])
                assert end >= start, "an empty split must clamp kv_end to at least kv_start"
                pages_by_row[row].extend(self.buffers["kv_indices"][base + start:base + end].tolist())
            assert torch.equal(self._view(14)[active:], self.original_ends[active:]), "unused work capacity was overwritten"
        else:
            metadata = plan["metadata"]
            for row in range(q.shape[0]):
                pages_by_row[row] = metadata.kv_indices[metadata.kv_indptr[row]:metadata.kv_indptr[row + 1]].tolist()
        for row, pages in enumerate(pages_by_row):
            if pages:
                keys = ckv[pages, 0].float()
                scores = q[row].float() @ keys.T * plan["sm_scale"]
                result_lse[row] = torch.logsumexp(scores, dim=-1)
                output[row] = (torch.softmax(scores, dim=-1) @ keys).to(q.dtype)
        return output, result_lse

    def _view(self, field, count=None):
        start = self._plan_info[field] // 4
        return self._int_workspace_buffer.view(torch.int32)[start:start + (self.max_works if count is None else count)]


_RECORDED_INIT = (
    "(self, float_workspace_buffer, use_cuda_graph=False, qo_indptr=None, kv_indptr=None, "
    "kv_indices=None, kv_len_arr=None, backend='auto')"
)
_RECORDED_PLAN = (
    "(self, qo_indptr=None, kv_indptr=None, kv_indices=None, kv_len_arr=None, num_heads=None, head_dim_ckv=None, "
    "head_dim_kpe=None, page_size=None, causal=None, sm_scale=None, q_data_type=None, kv_data_type=None, "
    "use_profiler=False, *, metadata=None, cum_seq_lens_q=None, block_tables=None, seq_lens=None, max_q_len=None, "
    "query_layout=None, kv_cache_layout=None, lse_mode='none', output_dtype=None, output_scale='none', "
    "scale_mode='default', skip_softmax=False, enable_pdl=None, use_sinks=False)"
)
_RECORDED_RUN = (
    "(self, q_nope=None, q_pe=None, ckv_cache=None, kpe_cache=None, out=None, lse=None, return_lse=False, "
    "profiler_buffer=None, kv_len=None, page_table=None, return_lse_base_on_e=False, o_scale=None, *, query=None, "
    "kv_cache=None, ckv_scale=None, ckv_scale_arr=None, kpe_scale=None, sinks=None, "
    "skip_softmax_threshold_scale_factor=None, bmm1_scale=None, bmm2_scale=None)"
)


def test_kg_attn_graph_stub_pins_recorded_flashinfer_signatures():
    assert str(inspect.signature(_BatchMLAPagedAttentionWrapper.__init__)) == _RECORDED_INIT
    assert str(inspect.signature(_BatchMLAPagedAttentionWrapper.plan)) == _RECORDED_PLAN
    assert str(inspect.signature(_BatchMLAPagedAttentionWrapper.run)) == _RECORDED_RUN


@pytest.fixture
def _backend(monkeypatch):
    global torch
    torch = pytest.importorskip("torch", reason="CPU torch is needed for FlashInfer graph contract tests")
    import deepinfer
    from deepinfer.platform import PlatformGPU, build_profile, platform_facts

    _BatchMLAPagedAttentionWrapper.instances = []
    package, mla = types.ModuleType("flashinfer"), types.ModuleType("flashinfer.mla")
    mla.BatchMLAPagedAttentionWrapper = _BatchMLAPagedAttentionWrapper
    mla.MLAPlanMetadata = _MLAPlanMetadata
    package.mla = mla
    monkeypatch.setitem(sys.modules, "flashinfer", package)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", mla)
    monkeypatch.setitem(sys.modules, "flash_mla", None)
    monkeypatch.setitem(sys.modules, "flash_mla.flash_mla_interface", None)
    capture = {"active": False}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture["active"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    platform = PlatformGPU()
    platform.profile = build_profile("sm90", capabilities=platform_facts("sm90").capabilities | {"flashinfer_mla_sparse"})
    monkeypatch.setitem(deepinfer.__dict__, "PLATFORM", platform)
    spec = importlib.util.spec_from_file_location("kg_attn_graph_backend", ROOT / "deepinfer/model_executor/layers/attention_backend.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Exercise exactly the production allocation contract while avoiding 128 MiB per CPU double.
    monkeypatch.setattr(module, "FLASHINFER_WORKSPACE_BYTES", 4096)
    return module, capture


def _cache(seed):
    values = 0.25 * torch.randn((3, 4, 512), generator=torch.Generator().manual_seed(seed))
    cache = torch.empty((3, 4, 1, 528), dtype=torch.uint8)
    cache[:, :, 0, :512].copy_(values.to(torch.float8_e4m3fn).view(torch.uint8))
    cache[:, :, 0, 512:].copy_((torch.arange(16) % 3 + 126).to(torch.uint8))
    return cache


def _reference(query, cache, indices, scale, *, lengths=None, sink=None, extra_cache=None,
               extra_indices=None, extra_lengths=None, head_dim_v=512):
    """Independent float32 reference: scalar slot selection and direct per-record UE8M0 decoding."""
    output = torch.zeros((*query.shape[:2], head_dim_v), dtype=torch.float32)
    lse = torch.full(query.shape[:2], -torch.inf, dtype=torch.float32)
    for row in range(query.shape[0]):
        selected = []
        for records, index, limit in ((cache, indices, lengths), (extra_cache, extra_indices, extra_lengths)):
            if index is None:
                continue
            for column in range(index.shape[1]):
                token = int(index[row, column])
                if limit is not None and column >= int(limit[row]):
                    continue
                if not 0 <= token < records.shape[0] * records.shape[1]:
                    continue
                record = records[token // records.shape[1], token % records.shape[1], 0]
                value = record[:512].clone().view(torch.float8_e4m3fn).float().reshape(16, 32)
                value = value * (2.0 ** (record[512:].float() - 127))[:, None]
                selected.append(value.flatten())
        if not selected:
            continue
        keys = torch.stack(selected)
        for head in range(query.shape[1]):
            scores = (query[row, head].float()[None, :] * keys).sum(dim=1) * scale
            lse[row, head] = torch.logsumexp(scores, dim=0)
            denominator = torch.logaddexp(lse[row, head], sink[head].float()) if sink is not None else lse[row, head]
            output[row, head] = (torch.exp(scores - denominator)[:, None] * keys[:, :head_dim_v]).sum(dim=0)
    return output, lse


def _assert_values(actual, expected, case):
    for name, candidate, reference, row in zip(("output", "lse"), actual, expected,
                                               ("attention.decode.graph", "attention.decode.graph.lse"), strict=True):
        assert candidate.shape == reference.shape
        assert torch.equal(torch.isneginf(candidate), torch.isneginf(reference))
        finite = torch.isfinite(reference)
        assert torch.isfinite(candidate[finite]).all()
        difference = (candidate[finite].float() - reference[finite]).abs()
        magnitude = reference[finite].abs().max().item() if finite.any() else 0.0
        error = difference.max().item() / max(magnitude, 1e-30) if difference.numel() else 0.0
        tolerance = TOLERANCES[(row, KERNEL)]
        print(f"{case} {name}: observed {error:.8g}, tolerance {tolerance.bound:.8g}; {tolerance.reason}")
        assert error <= tolerance.bound


def _decode(module, query, cache, indices, scale, **kwargs):
    return module.decode_mla_mqa_sparse(query, cache, kwargs.pop("head_dim_v", 512), indices, object(), scale, **kwargs)


def test_kg_attn_graph_plan_uses_upper_bounds_and_persistent_buffers(_backend):
    module, capture = _backend
    query = torch.zeros((4, 2, 512), dtype=torch.bfloat16)
    state = module._flashinfer_graph_state(query, 7, 0.25)
    wrapper = state._wrapper
    assert wrapper.init["use_cuda_graph"] and wrapper.init["backend"] == "fa3"
    plan, = wrapper.plans
    metadata = plan["metadata"]
    for name, expected in (("qo_indptr", [0, 1, 2, 3, 4]), ("kv_indptr", [0, 7, 14, 21, 28]),
                           ("kv_len_arr", [7, 7, 7, 7])):
        tensor = getattr(metadata, name)
        assert tensor.device.type == "cpu" and tensor.dtype == torch.int32
        assert tensor.tolist() == expected
        assert torch.equal(wrapper.buffers[name], tensor)
    assert metadata.kv_indices.device.type == "cpu"
    assert wrapper.buffers["kv_indices"].numel() == 4 * 7
    assert plan["num_heads"] == 2 and plan["head_dim_ckv"] == 512 and plan["head_dim_kpe"] == 0
    assert plan["page_size"] == 1 and plan["causal"] is False and plan["sm_scale"] == 0.25
    assert plan["q_data_type"] == plan["kv_data_type"] == torch.bfloat16
    assert plan["query_layout"] == plan["kv_cache_layout"] == "split" and plan["lse_mode"] == "basee"
    assert module._flashinfer_graph_state(query, 7, 0.25) is state
    assert len(wrapper.plans) == 1
    # A graph batch, top-k bound, head count, dtype or scale must not reuse an incompatible plan.
    for other, width, scale in ((query[:2], 7, 0.25), (query, 8, 0.25), (query[:, :1], 7, 0.25),
                                 (query.to(torch.float16), 7, 0.25), (query[..., :256], 7, 0.25), (query, 7, 0.5)):
        assert module._flashinfer_graph_state(other, width, scale) is not state
    capture["active"] = True
    assert module._flashinfer_graph_state(query, 7, 0.25) is state
    assert len(wrapper.plans) == 1


@pytest.mark.parametrize("with_sink", [False, True])
def test_kg_attn_graph_replay_lengths_holes_splits_and_empty_rows(_backend, monkeypatch, with_sink):
    module, capture = _backend
    query = (0.25 * torch.randn((3, 2, 512), generator=torch.Generator().manual_seed(71))).to(torch.bfloat16)
    cache, extra = _cache(72), _cache(73)
    indices = torch.tensor([[9, -1, 1, 11, 20], [2, 6, -1, 7, 8], [-1, 99, -1, 99, -1]], dtype=torch.int32)
    extra_indices = torch.tensor([[3, -1, 8], [99, 4, 5], [-1, -1, 99]], dtype=torch.int32)
    lengths, extra_lengths = torch.zeros(3, dtype=torch.int32), torch.zeros(3, dtype=torch.int32)
    sink = torch.tensor([0.2, -0.4]) if with_sink else None
    scale = 0.25
    state = module._flashinfer_graph_state(query, 8, scale)
    wrapper = state._wrapper
    pointers = {name: (id(tensor), tensor.data_ptr()) for name, tensor in wrapper.buffers.items()}
    original_plan = wrapper.plans[0]
    # A captured call must dispatch to FA3; the former all-torch captured path must fail this test.
    def no_torch(*args, **kwargs):
        raise AssertionError("captured FlashInfer decode fell back to torch")
    monkeypatch.setattr(module, "torch_sparse_decode", no_torch)
    capture["active"] = True
    for step, (main_live, extra_live) in enumerate((([0, 0, 0], [0, 0, 0]), ([5, 5, 5], [3, 3, 3]),
                                                   ([1, 1, 2], [0, 0, 1]), ([5, 4, 5], [3, 3, 3]))):
        if step == 3:
            indices[0, 0] = 0
        lengths.copy_(torch.tensor(main_live))
        extra_lengths.copy_(torch.tensor(extra_live))
        actual = _decode(module, query, cache, indices, scale, attn_sink=sink, index_length=lengths,
                         key_cache_extra=extra, indices_in_kvcache_extra=extra_indices,
                         index_length_extra=extra_lengths, head_dim_v=128)
        expected = _reference(query, cache, indices, scale, lengths=lengths, sink=sink, extra_cache=extra,
                              extra_indices=extra_indices, extra_lengths=extra_lengths, head_dim_v=128)
        _assert_values(actual, expected, f"replay {step}, sink={with_sink}")
        assert (actual[0][2] == 0).all() and torch.isneginf(actual[1][2]).all()
        assert len(wrapper.plans) == 1 and wrapper.plans[0] is original_plan
        assert {name: (id(tensor), tensor.data_ptr()) for name, tensor in wrapper.buffers.items()} == pointers
        assert wrapper.buffers["kv_indices"].numel() == 3 * 8
        assert wrapper.buffers["kv_len_arr"].tolist() == [int(torch.isfinite(expected[1][r, 0])) *
            sum(1 for index, limit in ((indices, lengths), (extra_indices, extra_lengths))
                for c in range(index.shape[1]) if c < int(limit[r]) and 0 <= int(index[r, c]) < 12)
            for r in range(3)]
    assert len(wrapper.runs) == 4
    assert wrapper._view(14)[3] > wrapper._view(13)[3], "split work did not grow again after shrinking"


def test_kg_attn_graph_uncaptured_warmup_prepares_even_when_all_rows_empty(_backend, monkeypatch):
    module, capture = _backend
    query = torch.zeros((2, 2, 512), dtype=torch.bfloat16)
    cache = _cache(74)
    indices = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.int32)
    lengths = torch.zeros(2, dtype=torch.int32)
    # All storage stays on CPU; only the production warmup's CUDA eligibility branch is mocked.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    actual = _decode(module, query, cache, indices, 0.25, index_length=lengths)
    graph_wrappers = [w for w in _BatchMLAPagedAttentionWrapper.instances if w.init["use_cuda_graph"]]
    wrapper, = graph_wrappers
    assert wrapper.plans[0]["metadata"].kv_len_arr.tolist() == [4, 4]
    _assert_values(actual, _reference(query, cache, indices, 0.25, lengths=lengths), "zero-length warmup")
    capture["active"] = True
    lengths.fill_(4)
    actual = _decode(module, query, cache, indices, 0.25, index_length=lengths)
    _assert_values(actual, _reference(query, cache, indices, 0.25, lengths=lengths), "growth after empty warmup")
    assert len(wrapper.plans) == len(wrapper.runs) == 1


def test_kg_attn_graph_capability_absent_keeps_torch_decode(_backend):
    module, capture = _backend
    from deepinfer.platform import build_profile

    module.PLATFORM.profile = build_profile("sm90")
    query = torch.zeros((1, 2, 512), dtype=torch.bfloat16)
    cache = _cache(75)
    indices = torch.tensor([[1, -1, 99]], dtype=torch.int32)
    capture["active"] = True
    actual = _decode(module, query, cache, indices, 0.25)
    _assert_values(actual, _reference(query, cache, indices, 0.25), "capability absent")
    assert not _BatchMLAPagedAttentionWrapper.instances


def test_kg_attn_graph_masked_nan_records_are_zeroed_before_fa3(_backend):
    module, capture = _backend
    query = torch.zeros((2, 2, 512), dtype=torch.bfloat16)
    cache = _cache(76)
    cache[0, 0, 0, :512].fill_(127)  # E4M3 NaN in an unwritten slot used by safe invalid gathers.
    indices = torch.tensor([[-1, 1, 99, -1], [-1, 2, 3, 99]], dtype=torch.int32)
    lengths = torch.tensor([4, 2], dtype=torch.int32)
    state = module._flashinfer_graph_state(query, 4, 0.25)
    capture["active"] = True
    actual = _decode(module, query, cache, indices, 0.25, index_length=lengths)
    expected = _reference(query, cache, indices, 0.25, lengths=lengths)
    _assert_values(actual, expected, "masked NaN records")
    pages = state._wrapper.runs[0]["kv_cache"][0]
    invalid_slots = torch.tensor([True, False, True, True, True, False, True, True])
    assert (pages[invalid_slots] == 0).all()
    # FA3 can prefetch these masked tail indices up to the original planned width.
    tail_pages = pages[state._wrapper.buffers["kv_indices"].long()]
    assert torch.isfinite(tail_pages).all()


def test_kg_attn_graph_missing_warmup_cannot_plan_inside_capture(_backend):
    module, capture = _backend
    query = torch.zeros((2, 2, 512), dtype=torch.bfloat16)
    capture["active"] = True
    with pytest.raises(RuntimeError, match="warmed up before capture"):
        module._flashinfer_graph_state(query, 4, 0.25)
    assert not _BatchMLAPagedAttentionWrapper.instances


@pytest.mark.parametrize("broken", ["size", "unaligned_offset", "invalid_work_count"])
def test_kg_attn_graph_unknown_fa3_schedule_layout_is_rejected(_backend, monkeypatch, broken):
    module, _ = _backend
    original = _BatchMLAPagedAttentionWrapper.plan

    def broken_plan(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if broken == "size":
            self._plan_info.pop()
        elif broken == "unaligned_offset":
            self._plan_info[13] += 1
        else:
            self._view(15, 3)[self._plan_info[1]] = self.max_works + 1

    monkeypatch.setattr(_BatchMLAPagedAttentionWrapper, "plan", broken_plan)
    query = torch.zeros((2, 2, 512), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Unsupported FlashInfer FA3 graph plan layout"):
        module._flashinfer_graph_state(query, 4, 0.25)


@pytest.mark.parametrize("rows,width", [(0, 4), (2, 0)])
def test_kg_attn_graph_empty_batch_or_topk_needs_no_plan(_backend, rows, width):
    module, capture = _backend
    query = torch.zeros((rows, 2, 512), dtype=torch.bfloat16)
    cache = _cache(77)
    indices = torch.zeros((rows, width), dtype=torch.int32)
    capture["active"] = True
    actual = module.flashinfer_sparse_decode(query, cache, indices, 0.25, head_dim_v=128)
    expected = _reference(query, cache, indices, 0.25, head_dim_v=128)
    _assert_values(actual, expected, f"empty rows={rows}, width={width}")
    assert (actual[0] == 0).all() and torch.isneginf(actual[1]).all()
    assert not _BatchMLAPagedAttentionWrapper.instances
