"""Standalone paged-cache glue, called directly because it has no kernels.toml role.

The real store/load adapters run against their CUDA TileLang factories. Loading
only those adapter definitions avoids importing the unrelated backend dispatcher.
References use torch arithmetic and explicit physical byte offsets, never the
engine's cast/store/load reference helpers or split_kv_cache views. On unsupported
devices only a recognized compiler architecture error is a recorded skip.
"""

from __future__ import annotations

import importlib
import types

import pytest

from ._fixture import Tolerance, definitions, skip

pytestmark = pytest.mark.numerics

_BASE = "deepinfer/model_executor/layers/tilelang_ops/"
_KERNEL = "store_kv_cache+load_paged_kv_cache"
_CASES = [
    (name, page)
    for name, pages in (
        ("V41_FORMAT", (64, 133)),
        ("V41_FP4_FORMAT", (64, 133)),
        ("FP4_INDEX_KV_FORMAT", (32, 64)),
        ("FP8_FLOAT32_SF_INDEX_KV_FORMAT", (32, 64)),
        ("MXFP8_INDEX_KV_FORMAT", (32, 64)),
        ("bf16", (64, 133)),
    )
    for page in pages
]
TOLERANCES = {
    ("cache.bytes", _KERNEL): Tolerance(0.0, "storage, untouched canaries and encoded index loads are byte-exact"),
    ("cache.decoded", _KERNEL): Tolerance(2.0**-8, "one BF16 output rounding after decoding the same stored values in FP32"),
    ("cache.bf16", _KERNEL): Tolerance(0.0, "BF16 cache copies exactly; the FP32 reference reads the same BF16 input"),
    ("cache.fp8", _KERNEL): Tolerance(2.0**-4 + 2.0**-8, "E4M3 storage rounding (2^-4) plus one BF16 load rounding (2^-8)"),
    ("cache.fp4", _KERNEL): Tolerance(0.25 + 2.0**-8, "E2M1 nearest rounding, including subnormals, plus BF16 load rounding"),
}


def _adapters(env, monkeypatch, format_name):
    try:
        import tilelang

        common = importlib.import_module("deepinfer.model_executor.layers.tilelang_ops.cache_common")
        store_ops = importlib.import_module("deepinfer.model_executor.layers.tilelang_ops.cuda.store_kv_cache")
        load_ops = importlib.import_module("deepinfer.model_executor.layers.tilelang_ops.cuda.load_paged_kv_cache")
    except ImportError as exc:
        skip("cache", _KERNEL, f"TileLang cache dependency is not importable ({exc})", env.label)
    monkeypatch.setattr(common, "PLATFORM", env.platform)
    ops = types.SimpleNamespace(store_kv_cache_tl=store_ops.store_kv_cache_tl,
                                load_paged_kv_cache_tl=load_ops.load_paged_kv_cache_tl)
    namespace = {**vars(common), "torch": env.torch, "PLATFORM": env.platform, "ops": ops}
    # Do not copy module identity into definitions()' fresh module.
    namespace = {key: value for key, value in namespace.items() if not key.startswith("__")}
    store = definitions(monkeypatch, _BASE + "store_kv_cache.py", {"_flatten_kv", "store_kv_cache"}, **namespace)
    load = definitions(monkeypatch, _BASE + "load_paged_kv_cache.py", {"load_paged_kv_cache"}, **namespace)
    if format_name == "bf16":
        layout = common.KVCacheFormat(None, 0, 0, 512, False, None, "Plain BF16, four 128-wide heads")
    else:
        layout = getattr(common, format_name)
    return layout, store.store_kv_cache, load.load_paged_kv_cache, tilelang.__version__


def _call(env, version, operation, *args, **kwargs):
    try:
        result = operation(*args, **kwargs)
        env.torch.cuda.synchronize()
        return result
    except Exception as exc:
        # TileLang 0.1.15 rejects the kernels' unconditional T.pdl_sync on SM89.
        # Do not turn unrelated compilation, launch or numerical defects into skips.
        if env.capability < (9, 0) and type(exc).__name__ == "InternalError" and "PDL is not supported" in str(exc):
            detail = next(line.strip() for line in str(exc).splitlines() if "PDL is not supported" in line)
            skip("cache", _KERNEL, f"TileLang {version} {operation.__name__}: {detail}", env.label)
        raise


def _check(env, row, reference, candidate, case):
    env.check(row, _KERNEL, reference.float(), candidate, case=case, tolerance=TOLERANCES[(row, _KERNEL)])


def _bytes(env, reference, candidate, case):
    # Include a common nonzero byte because Env.check's metric has no zero-scale
    # convention; this keeps an all-zero padding buffer an exact comparison too.
    torch = env.torch
    sentinel = torch.ones(1, dtype=torch.uint8, device=env.device)
    ref = torch.cat((reference.contiguous().view(torch.uint8).flatten(), sentinel))
    got = torch.cat((candidate.contiguous().view(torch.uint8).flatten(), sentinel))
    _check(env, "cache.bytes", ref, got, case)
    assert torch.equal(ref, got), case


def _encode(torch, source, layout):
    """Independent FP32 quantization; return value bytes, scale bytes, FP32 decode."""
    n = source.shape[0]
    if layout.quantized_dtype is None:
        return source.contiguous().view(torch.uint8), None, source.float()
    group = layout.elements_per_sf
    blocks = source.float().reshape(n, -1, group)
    amax = blocks.abs().amax(-1)
    if layout.sf_format == "e4m3":
        scales = (amax.clamp_min(6.0 * 2.0**-9) * (1.0 / 6.0)).clamp_max(448.0).to(torch.float8_e4m3fn).float()
        scale_bytes = scales.to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        margin, largest = (1e-4, 448.0) if layout.quantized_dtype == "e4m3" else (6.0 * 2.0**-126, 6.0)
        exponents = torch.ceil(torch.log2(amax.clamp_min(margin) / largest))
        scales = torch.exp2(exponents)
        scale_bytes = ((exponents + 127).to(torch.uint8) if layout.sf_format == "ue8m0"
                       else scales.contiguous().view(torch.uint8))
    # Match the FP32 reciprocal rounding boundary before the E2M1 conversion;
    # replacing multiplication by division can change midpoint tie decisions.
    scaled = blocks * scales.reciprocal()[..., None]
    if layout.quantized_dtype == "e4m3":
        q = scaled.to(torch.float8_e4m3fn)
        value_bytes = q.reshape(n, -1).view(torch.uint8)
        decoded = q.float() * scales[..., None]
    else:
        # IEEE E2M1 magnitudes, with even codes first for round-to-nearest-even.
        codes = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=source.device)
        table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=source.device)
        nearest = (scaled.abs()[..., None] - table[codes]).abs().argmin(-1)
        magnitude = codes[nearest]
        signed = (magnitude | (torch.signbit(scaled).long() << 3)).to(torch.uint8).reshape(n, -1)
        value_bytes = signed[:, 0::2] | (signed[:, 1::2] << 4)
        decoded = table[magnitude] * torch.where(torch.signbit(scaled), -1., 1.) * scales[..., None]
    return value_bytes, scale_bytes.reshape(n, -1), decoded.reshape(n, -1)


def _cache(env, layout, page):
    """Four pages with a nonzero storage offset, extra page pitch and guard bytes."""
    torch = env.torch
    width = layout.bytes_per_token
    pitch = ((page * width + 511) // 512 + 1) * 512
    guard = 512
    backing = torch.full((2 * guard + 4 * pitch,), 0xA5, dtype=torch.uint8, device=env.device)
    if layout.quantized_dtype is None:
        cache = backing.view(torch.bfloat16).as_strided((4, page, 4, 128), (pitch // 2, 512, 128, 1), guard // 2)
    else:
        cache = backing.as_strided((4, page, 1, width), (pitch, width, width, 1), guard)
    return backing, cache, pitch, guard


def _put(backing, layout, page, pitch, guard, slot, values, scales):
    block, offset = divmod(slot, page)
    base = guard + block * pitch
    if layout.token_interleaved or layout.quantized_dtype is None:
        base += offset * layout.bytes_per_token
        backing[base:base + values.numel()] = values
        if scales is not None:
            backing[base + values.numel():base + values.numel() + scales.numel()] = scales
    else:
        start = base + offset * layout.quantized_bytes
        backing[start:start + values.numel()] = values
        start = base + page * layout.quantized_bytes + offset * layout.sf_bytes
        backing[start:start + scales.numel()] = scales


def _source(env, layout, n, salt):
    torch = env.torch
    source = env.randn((n, layout.num_elements), salt, torch.bfloat16)
    # Multiple scale groups and magnitudes, including an all-zero group and
    # FP8's minimum-amax clamp. Use the rounded BF16 inputs in the FP32 oracle.
    group = layout.elements_per_sf or 32
    factors = torch.exp2((torch.arange(layout.num_elements // group, device=env.device) % 7 - 3).float())
    source = (source.float().reshape(n, -1, group) * factors[None, :, None]).reshape_as(source).to(torch.bfloat16)
    source[0, :group] = 0
    source[2, :group] *= 2.0**-20
    return source


def _decoded(torch, result, layout):
    if result.bf16_data is not None:
        return result.bf16_data.float()
    raw = result.quantized_data.contiguous().view(torch.uint8)
    scale_bytes = result.sf_data.contiguous().view(torch.uint8).reshape(raw.shape[0], -1)
    if layout.sf_format == "ue8m0":
        scales = torch.exp2(scale_bytes.float() - 127)
    else:
        scales = scale_bytes.view(torch.float32)
    if layout.quantized_dtype == "e4m3":
        values = raw.view(torch.float8_e4m3fn).float()
    else:
        code = torch.stack((raw & 15, raw >> 4), -1).flatten(-2).long()
        table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=raw.device)
        values = table[code & 7] * torch.where((code & 8) != 0, -1., 1.)
    return (values.reshape(raw.shape[0], -1, layout.elements_per_sf) * scales[..., None]).flatten(1)


@pytest.mark.parametrize(("format_name", "page"), _CASES, ids=[f"{name}-page{page}" for name, page in _CASES])
def test_glue_cache_round_trip(env, monkeypatch, format_name, page):
    layout, store, load, version = _adapters(env, monkeypatch, format_name)
    torch = env.torch
    case = f"{format_name} page={page} sparse slots, -1 padding, canaries"
    backing, cache, pitch, guard = _cache(env, layout, page)
    expected = backing.clone()
    slots = [page + 1, -1, 0, 3 * page - 1, page - 1, 2 * page, -1,
             page, 4 * page - 1, 5, 2 * page + 3, -1, 3 * page + 2,
             2, page + 7, 3 * page, 9, 2 * page - 1, -1]
    source = _source(env, layout, len(slots), 401)
    # Plain BF16 accepts the noncontiguous per-token slice of a fused KV input.
    if layout.quantized_dtype is None:
        fused = env.randn((len(slots), 1536), 402, torch.bfloat16)
        fused[:, :512] = source
        source = fused[:, :512]
    values, scales, decoded = _encode(torch, source, layout)
    for token, slot in enumerate(slots):
        if slot != -1:
            _put(expected, layout, page, pitch, guard, slot, values[token], None if scales is None else scales[token])
    mapping = torch.tensor(slots, dtype=torch.int32, device=env.device)
    _call(env, version, store, source, cache, mapping, layout=layout)
    _bytes(env, expected, backing, case + " stored values/scales and untouched holes")
    # Padding and an empty input must preserve every byte, including slot zero.
    for label, x, m in (("all padding", source, torch.full_like(mapping, -1)),
                        ("empty", source[:0], mapping[:0])):
        _call(env, version, store, x, cache, m, layout=layout)
        _bytes(env, expected, backing, case + " " + label)

    tokens = [i for i, slot in enumerate(slots) if slot >= 0][::-1]
    segments = [[slots[i] // page, slots[i] % page, slots[i] % page + 1, dst] for dst, i in enumerate(tokens)]
    segments.append([-1, 2, 4, len(tokens)])
    metadata = torch.tensor(segments, dtype=torch.int32, device=env.device)
    result = _call(env, version, load, cache, metadata, len(tokens) + 2, layout=layout)
    candidate = _decoded(torch, result, layout)
    zeros = torch.zeros((2, layout.num_elements), device=env.device)
    encoded_ref = torch.cat((decoded[tokens], zeros))
    _check(env, "cache.decoded", encoded_ref, candidate, case + " load vs FP32 decode")
    kind = "bf16" if layout.quantized_dtype is None else "fp8" if layout.quantized_dtype == "e4m3" else "fp4"
    _check(env, "cache." + kind, torch.cat((source[tokens].float(), zeros)), candidate, case + " round trip vs FP32 input")
    _bytes(env, zeros.to(torch.bfloat16), candidate[-2:].to(torch.bfloat16), case + " zero-fill load")
    if result.bf16_data is not None and layout.quantized_dtype is None:
        _bytes(env, source[tokens], result.bf16_data[:-2], case + " exact BF16 output")
    if result.quantized_data is not None:
        _bytes(env, values[tokens], result.quantized_data[:-2], case + " exact index values")
        _bytes(env, scales[tokens], result.sf_data[:-2], case + " exact index scales")
    _bytes(env, expected, backing, case + " load leaves cache unchanged")


@pytest.mark.parametrize(("format_name", "page"), _CASES, ids=[f"{name}-page{page}" for name, page in _CASES])
def test_glue_cache_load_segments(env, monkeypatch, format_name, page):
    layout, _, load, version = _adapters(env, monkeypatch, format_name)
    torch = env.torch
    case = f"{format_name} page={page} full/partial/repeated/reordered/zero segments"
    backing, cache, pitch, guard = _cache(env, layout, page)
    source = _source(env, layout, 4 * page, 403)
    values, scales, decoded = _encode(torch, source, layout)
    for slot in range(4 * page):
        _put(backing, layout, page, pitch, guard, slot, values[slot], None if scales is None else scales[slot])
    before = backing.clone()
    # Metadata order is deliberately different from destination order. Full
    # pages and odd segment starts cross the load kernel's internal token tiles.
    ranges = [(3, page - 3, page, page + 5), (1, 0, page, 2),
              (-1, 1, 4, page + 2), (0, 1, 3, 0), (1, page - 1, page, page + 8),
              (2, 5, 5, 0)]
    total = page + 9
    supplied = layout.do_cast or layout.quantized_dtype is None
    # Only BF16-returning layouts accept initialized output with uncovered rows.
    out = env.randn((total + 2, layout.num_elements), 404, torch.bfloat16) if supplied else None
    if supplied:
        total += 2
    reference = out.float().clone() if supplied else torch.zeros((total, layout.num_elements), device=env.device)
    expected_values = torch.zeros((total, values.shape[-1]), dtype=torch.uint8, device=env.device)
    expected_scales = None if scales is None else torch.zeros((total, scales.shape[-1]), dtype=torch.uint8, device=env.device)
    for block, begin, end, dst in ranges:
        length = end - begin
        if block == -1:
            reference[dst:dst + length] = 0
        else:
            index = slice(block * page + begin, block * page + end)
            reference[dst:dst + length] = decoded[index]
            expected_values[dst:dst + length] = values[index]
            if scales is not None:
                expected_scales[dst:dst + length] = scales[index]
    metadata = torch.tensor(ranges, dtype=torch.int32, device=env.device)
    result = _call(env, version, load, cache, metadata, total, out, layout=layout)
    _check(env, "cache.decoded", reference, _decoded(torch, result, layout), case + " independent encoded cache")
    if supplied:
        assert result.bf16_data.data_ptr() == out.data_ptr()
        _bytes(env, reference.to(torch.bfloat16), result.bf16_data, case + " BF16 decode/holes/zero-fill bytes")
        empty = torch.empty((0, 4), dtype=torch.int32, device=env.device)
        after = out.clone()
        result = _call(env, version, load, cache, empty, total, out, layout=layout)
        _bytes(env, after, result.bf16_data, case + " empty metadata preserves out")
    else:
        _bytes(env, expected_values, result.quantized_data, case + " index value bytes including zero fill")
        _bytes(env, expected_scales, result.sf_data, case + " packed scale bytes including zero fill")
    _bytes(env, before, backing, case + " read-only cache with page gaps")
