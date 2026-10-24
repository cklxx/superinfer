import ctypes
import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from superinfer.disagg.transfer import KVLayout, LoopbackTransfer, TransferState
from superinfer.engine import deepinfer_adapter as adapter
from superinfer.engine.types import EngineRole, ParallelLayout
from superinfer.models import registry
from superinfer.models.tokenizer import Tokenizer
from superinfer.server import launch
from superinfer.server.args import ServerArgs
from tests.server.adapter.fakes import Policy
from tests.server.adapter.test_engine_fake_worker import config


class FakeTokenizer:
    eos_token_id = 1
    byte_decoder = {"a": 97, "Ġ": 32}

    def __len__(self):
        return 129301

    def encode(self, text, **kwargs):
        return [0, 97] if kwargs["add_special_tokens"] else [97]

    def decode(self, ids, **kwargs):
        assert kwargs["clean_up_tokenization_spaces"] is False
        return "a"

    def convert_ids_to_tokens(self, token_id):
        return {0: "<0xE2>", 1: "<0x82>", 2: "<0xAC>", 3: "Ġa", 4: "▁word", 5: "a"}.get(token_id)


def test_tokenizer_wrapper(monkeypatch):
    calls = []

    def load(path, trust):
        calls.append((path, trust))
        return FakeTokenizer()

    monkeypatch.setattr(adapter, "_get_hf_tokenizer", load)
    tokenizer = adapter.load_tokenizer("/fake", True)
    assert isinstance(tokenizer, Tokenizer)
    assert tokenizer.vocab_size == 129301 and tokenizer.eos_token_ids == (1,)
    assert tokenizer.encode("a", True) == [0, 97]
    assert tokenizer.encode("a", False) == [97]
    assert tokenizer.decode([97], False) == "a"
    assert calls == [("/fake", True)]
    assert b"".join(tokenizer.token_to_bytes(i) for i in range(3)) == "€".encode()
    assert tokenizer.token_to_bytes(3) == b" a"
    assert tokenizer.token_to_bytes(4) == b" word"
    with pytest.raises(ValueError, match="unknown token"):
        tokenizer.token_to_bytes(99)


def test_fast_bytelevel_tokens():
    hf = FakeTokenizer()
    hf.byte_decoder = None
    hf.backend_tokenizer = SimpleNamespace(to_str=lambda: '{"decoder":{"type":"ByteLevel"}}')
    assert adapter._Tokenizer(hf).token_to_bytes(3) == b" a"


def test_device_assignment_preserves_visible_ids(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c,GPU-d")
    adapter._configure_devices(config(parallel=ParallelLayout(2, 4, 2)), 1)
    assert __import__("os").environ["CUDA_VISIBLE_DEVICES"] == "GPU-c,GPU-d"
    assert __import__("os").environ["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] == "0"


def test_multinode_device_assignment(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    adapter._configure_devices(config(parallel=ParallelLayout(4, 8, 2, 2), node_rank=1), 3)
    assert __import__("os").environ["CUDA_VISIBLE_DEVICES"] == "2,3"


def test_insufficient_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="needs 2 visible devices"):
        adapter._configure_devices(config(parallel=ParallelLayout(2, 4, 2)), 0)


def test_force_unfused_before_permutation(monkeypatch):
    class AttentionBase:
        def __init__(self):
            self.use_fused_norm_rope_attn_rope_cast = True

    class Attention(AttentionBase):
        def __init__(self):
            super().__init__()
            self.permuted = self.use_fused_norm_rope_attn_rope_cast

    monkeypatch.setattr(adapter, "import_module", lambda name: SimpleNamespace(V4AttentionBase=AttentionBase))
    adapter._force_unfused_attention()
    attn = Attention()
    assert not attn.use_fused_norm_rope_attn_rope_cast and not attn.permuted
    attn.use_fused_norm_rope_attn_rope_cast = True
    assert not attn.use_fused_norm_rope_attn_rope_cast


def test_context_worker_reapplies_unfused(monkeypatch):
    calls = []
    monkeypatch.setattr(adapter, "_force_unfused_attention", lambda: calls.append("unfused"))
    modules = {
        "deepinfer.worker.runtime_config": SimpleNamespace(expose_all_gpus_to_cuda_driver=lambda: calls.append("devices")),
        "deepinfer.worker.worker": SimpleNamespace(Worker=lambda *args: calls.append(args)),
    }
    monkeypatch.setattr(adapter, "import_module", modules.__getitem__)
    adapter._spawn_context_worker("config")
    assert calls == ["devices", "unfused", ("config",)]


def test_native_engine_args(monkeypatch):
    calls = []

    class Args:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    modules = {
        "deepinfer.engine.llm_engine": SimpleNamespace(),
        "deepinfer.engine.arg_utils": SimpleNamespace(EngineArgs=Args),
        "deepinfer.engine.engine_type": SimpleNamespace(EngineType=SimpleNamespace(NORMAL="normal", PROMPT="prompt", COMPLETION="decode")),
    }
    monkeypatch.setattr(adapter, "import_module", modules.__getitem__)
    monkeypatch.setattr(adapter, "_force_unfused_attention", lambda: None)
    engine_cls = SimpleNamespace(from_engine_args=lambda args: args)
    monkeypatch.setattr(adapter, "engine_class_for_role", lambda role, transfer: engine_cls)
    adapter._make_native_engine(config(parallel=ParallelLayout(2, 4, 2), max_num_batched_tokens=100), 1)
    assert calls[0]["engine_rank"] == 1 and calls[0]["engine_type"] == "normal"
    assert calls[0]["data_parallel_size"] == 2 and calls[0]["context_parallel_size"] == 2
    assert calls[0]["expert_parallel_size"] == 4 and calls[0]["max_num_batched_tokens"] == 100
    assert modules["deepinfer.engine.llm_engine"]._spawn_worker is adapter._spawn_context_worker


def test_prefix_flag_fails_clearly_before_native_import(monkeypatch):
    monkeypatch.setenv("SUPERINFER_PREFIX_CACHE", "1")
    with pytest.raises(RuntimeError, match="block table/checkpoints"):
        adapter._make_native_engine(config(), 0)


@pytest.mark.parametrize("role", [EngineRole.PREFILL, EngineRole.DECODE])
def test_pd_fails_before_weight_loading(role):
    with pytest.raises(RuntimeError, match="native KV layout and first-token metadata"):
        adapter._make_native_engine(config(role=role), 0)


def test_profile_precision_is_explicit(tmp_path, monkeypatch):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"precision": "checkpoint", "force_unfused_attention": False}))
    monkeypatch.setenv("SUPERINFER_PROFILE", str(path))
    profile = adapter._execution_profile()
    assert profile.precision == "checkpoint" and profile.force_unfused_attention is False
    path.write_text(json.dumps({"precision": "bf16_dequant"}))
    with pytest.raises(RuntimeError, match="H200 requires offline FP4"):
        adapter._execution_profile()


@pytest.mark.parametrize("data", [{"extra": True}, [], {"force_unfused_attention": "false"}])
def test_invalid_profile(tmp_path, monkeypatch, data):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data))
    monkeypatch.setenv("SUPERINFER_PROFILE", str(path))
    with pytest.raises(ValueError, match="profile"):
        adapter._execution_profile()


@pytest.mark.parametrize("role", [EngineRole.UNIFIED, EngineRole.PREFILL, EngineRole.DECODE])
def test_role_class_hooks(monkeypatch, role):
    class Native:
        def finalize_seq(self, seq):
            self.freed = seq

    monkeypatch.setattr(adapter, "import_module", lambda name: SimpleNamespace(LLMEngine=Native))
    transfer = None if role == EngineRole.UNIFIED else SimpleNamespace(endpoint="loopback://test")
    cls = adapter.engine_class_for_role(role, transfer)
    if role == EngineRole.UNIFIED:
        assert cls is Native
        return
    engine = cls()
    with pytest.raises(RuntimeError, match="DeepInfer PD is unavailable"):
        engine.init_pd_split()
    seq = SimpleNamespace(request_id="r", block_table=[1, 2], state_id=3, num_cached_tokens=8, last_output_token=5)
    with pytest.raises(RuntimeError, match="PD_FINGERPRINT_REQUIRED"):
        engine._export(seq, 17)
    engine.kv_layout = SimpleNamespace(fingerprint="v1:probe:fp16:8")
    export = engine._export(seq, 17)
    target = engine._import(seq, 17)
    assert export.room == target.room == 17 and export.block_ids == target.block_ids == (1, 2)
    assert export.first_token_id == 5 and export.num_tokens == 8 and export.state_slot == 3
    engine.finalize_seq(seq)
    assert engine.freed is seq
    for hook in [engine.pe_prepare_save_kvcache, engine.pe_do_save_kvcache, engine.do_save_kvcache]:
        with pytest.raises(RuntimeError, match="native layout bridge"):
            hook([seq], [])
    with pytest.raises(RuntimeError, match="native layout bridge"):
        engine.send_processed_prompts()


@pytest.mark.parametrize("skew", [None, "v2:probe:fp16:8", "v1:other:fp16:8", "v1:probe:bf16:8"])
def test_native_export_carries_registered_layout_fingerprint(monkeypatch, skew):
    """E10: the dormant native descriptor must pass publish()'s fingerprint check; skew is refused."""
    monkeypatch.setattr(adapter, "import_module", lambda name: SimpleNamespace(LLMEngine=type("Native", (), {})))
    backend = LoopbackTransfer()
    arena = ctypes.create_string_buffer(8 * 3 + 8 * 4)
    layout = KVLayout(8, 3, 8, 4, (ctypes.addressof(arena),), "v1:probe:fp16:8")  # fake native layout
    backend.register(layout)
    engine = adapter.engine_class_for_role(EngineRole.PREFILL, backend)()
    engine.kv_layout = layout if skew is None else replace(layout, fingerprint=skew)
    seq = SimpleNamespace(request_id="r", block_table=[1, 2], state_id=3, num_cached_tokens=8, last_output_token=5)
    export = engine._export(seq, 17)
    assert export.fingerprint == engine.kv_layout.fingerprint
    if skew is None:
        backend.publish(export)
        assert backend.poll(17) == TransferState.PENDING
    else:
        with pytest.raises(ValueError, match="PD_FINGERPRINT_MISMATCH"):
            backend.publish(export)
        assert backend.poll(17) == TransferState.FAILED
    backend.release(17)


@pytest.mark.parametrize(
    ("role", "transfer"),
    [
        (EngineRole.UNIFIED, object()),
        (EngineRole.PREFILL, None),
        (EngineRole.DECODE, None),
        (EngineRole.ROUTER, None),
    ],
)
def test_invalid_roles_and_transfer(role, transfer):
    with pytest.raises(ValueError):
        adapter.DeepInferEngine(config(role=role), Policy(), transfer)


@pytest.mark.parametrize("parallel", [ParallelLayout(0), ParallelLayout(3, 2), ParallelLayout(3, 3, 1, 2)])
def test_invalid_parallel_layout(parallel):
    with pytest.raises(ValueError):
        adapter.DeepInferEngine(config(parallel=parallel), Policy(), None)


@pytest.mark.parametrize("role", [EngineRole.UNIFIED, EngineRole.PREFILL, EngineRole.DECODE])
def test_launcher(tmp_path, monkeypatch, role):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["DeepseekV41ForCausalLM"]}))
    spec = registry.spec_for(registry.ModelFamily.DEEPSEEK_V4_1)
    calls = []

    def resolve(data):
        calls.append(data)
        return spec

    monkeypatch.setattr(registry, "resolve_family", resolve)
    # Supply only the frozen constructor surface; tests do not import D's implementation.
    policy_module = SimpleNamespace(RoundRobinRankPolicy=Policy, PrefillQuotaRankPolicy=Policy, DecodeBalanceRankPolicy=Policy)
    monkeypatch.setitem(sys.modules, "superinfer.balance.policy", policy_module)
    transfer_module = sys.modules["superinfer.disagg.transfer"]
    transfer = SimpleNamespace(endpoint="loopback://test")
    monkeypatch.setattr(transfer_module, "make_kv_transfer", lambda kind, host: transfer)
    tokenizer = adapter._Tokenizer(FakeTokenizer())
    monkeypatch.setattr(adapter, "load_tokenizer", lambda path, trust: tokenizer)
    from superinfer.disagg.transfer import KVTransferKind

    args = ServerArgs(
        engine="deepinfer",
        role=role,
        model=str(tmp_path),
        served_model_name="served",
        ep=4,
        cp=2,
        max_model_len=4096,
        kv_transfer=KVTransferKind.LOOPBACK if role != EngineRole.UNIFIED else None,
    )
    runtime = launch._build_deepinfer(args)
    assert runtime.tokenizer is tokenizer and runtime.spec == spec
    assert runtime.engine.info.model_id == "served"
    assert runtime.engine.info.parallel == ParallelLayout(2, 4, 2)
    assert runtime.engine._transfer is (transfer if role != EngineRole.UNIFIED else None)
    assert calls == [{"architectures": ["DeepseekV41ForCausalLM"]}]


def test_launcher_missing_local_path():
    with pytest.raises(FileNotFoundError, match="checkpoint directory"):
        launch._build_deepinfer(ServerArgs(engine="deepinfer", model="/nonexistent/superinfer-checkpoint"))


def test_launcher_unported_override(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="no DeepInfer engine architecture"):
        launch._build_deepinfer(ServerArgs(engine="deepinfer", model=str(tmp_path), model_family="kimi_k3"))


def test_idle_rank_still_steps_when_collective_has_work(monkeypatch):
    from superinfer.engine.ipc import Shutdown, WorkerReady
    from tests.server.adapter.fakes import FakeNativeEngine

    commands = []
    events = []
    engine = FakeNativeEngine(config(), 0)
    calls = []

    def step():
        calls.append("step")
        commands.append(Shutdown())
        return []

    engine.step = step
    engine.has_unfinished_requests = lambda: True
    transport = SimpleNamespace(
        commands={0: SimpleNamespace(poll=lambda timeout: bool(commands), recv_pyobj=lambda **kwargs: commands.pop(0))},
        events=SimpleNamespace(send_pyobj=events.append),
    )
    adapter._worker_loop(config(), 0, transport, engine)
    assert calls == ["step"] and isinstance(events[0], WorkerReady)


@pytest.mark.parametrize(
    ("local", "reduced", "expected"),
    [
        ((False, False), [0, 1], (False, False)),
        ((False, True), [0, 1], (False, False)),
        ((False, True), [0, 0], (False, True)),
        ((False, False), [1, 1], (True, False)),
    ],
)
def test_collective_control_flags(monkeypatch, local, reduced, expected):
    def reduce(flags, **kwargs):
        assert kwargs["group"] == "cpu-dp"
        flags[:] = reduced

    modules = {
        "torch": SimpleNamespace(tensor=lambda values, **kwargs: values, int32="int32"),
        "torch.distributed": SimpleNamespace(all_reduce=reduce, ReduceOp=SimpleNamespace(MAX="MAX")),
        "deepinfer.model_executor.parallel_utils.parallel_state": SimpleNamespace(
            PG=SimpleNamespace(cpu_data_parallel_group=lambda: "cpu-dp")
        ),
    }
    monkeypatch.setattr(adapter, "import_module", modules.__getitem__)
    engine = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=2))
    assert adapter._collective_controls(engine, *local) == expected
