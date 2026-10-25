# OPT-C: indexer operator numerics

Branch: `opt-tests-c`. Base: `92673ea`. Scope: the ten rows in
`docs/brief-opt-tests-C.md`, with edits confined to its two test files and this report.

Five DeepSeek rows have production call sites and receive numerical tests. Five GLM rows
are proposed gaps: their registry entries do not have production adapters in this tree.
The GLM test module documents those gaps without defining skip-only tests. The lead must
update the shared map; OPT-C does not own it.

## Row decisions

`covered` below means a numerical test exists, not that an unavailable kernel passed on
this device. The shared `.venv` has no torch, so every implemented row skips there.

| family/role/kernel | Status | Observed error and device, or skip reason | Fails-on-old-code evidence |
|---|---|---|---|
| `deepseek_v4_1/index/fp8_fp4_mqa_logits` | covered | Requires SM100 MX-FP4 DeepGEMM; this device is SM89 | Cannot execute the kernel or demonstrate a real-kernel mutation here: SM100 and DeepGEMM are unavailable |
| `deepseek_v4_1/candidate_index/fp8_fp4_sparse_mqa_logits` | covered | Requires SM100 MX-FP4 DeepGEMM; this device is SM89 | Same hardware/package limitation; mutation sensitivity remains unverified |
| `deepseek_v4_1/decode_index/fp8_fp4_paged_sparse_mqa_logits` | covered | Requires SM100 MX-FP4 DeepGEMM; this device is SM89 | Same hardware/package limitation; mutation sensitivity remains unverified |
| `deepseek_v4_1/index_topk/triton_topk_remap` | covered | Widths 512 and 8192: observed `0.000e+00`, tolerance `0.000e+00`, NVIDIA GeForce RTX 4070 Ti SUPER SM89 (SM90 profile) | Off-by-one physical-page mutation in `MQA._topk_decode` fails both cases: errors `6.772e-02` and `7.637e-03`; see reproduction below |
| `deepseek_v4_1/index_topk/topk+convert_kv_index` | covered | `deep_select` is absent from the CUDA environment | Cannot demonstrate mutation failure for the real composition without `deep_select`; no replacement kernel is counted as evidence |
| `glm_5_3/deep_gemm.fp8_paged_mqa_logits/fp8_paged_mqa_logits` | gap: no GLM adapter; the registry names external vLLM DSA/DeepGEMM | `deep_gemm` and `vllm` absent in both prescribed environments | N/A: no production adapter to mutate |
| `glm_5_3/deep_gemm.fp8_paged_mqa_logits/triton_sparse_indexer` | gap: external vLLM sparse indexer has no engine integration here | `vllm` absent; no implementation under `deepinfer/` or `superinfer/` | N/A: no production adapter to mutate |
| `glm_5_3/indexer.topk/indexer_topk` | gap: external vLLM indexer top-k has no engine adapter here | `vllm` absent; registry names `get_indexer_topk` only | N/A: no production adapter to mutate |
| `glm_5_3/indexer.topk/flashinfer_topk` | gap: external FlashInfer top-k has no engine adapter here | `flashinfer` absent; option appears only in registry | N/A: no production adapter to mutate |
| `glm_5_3/glm5.kpool_compress/kpool_compress` | gap: external vLLM kpool compression lacks engine integration | `vllm` absent; the reduced `bench/small/kpool_compress.py` benchmark is not called by the engine | N/A: no production adapter to mutate |

## Gap evidence

`deepinfer/kernels.toml:302-326` declares the GLM options; its probe entries at
`880-906` name the external implementations. `superinfer/models/ports/glm53.py`
builds a model plan, while `superinfer/models/ports/runtime.py` declares
`PortRuntime.sparse_mla` as a protocol method. Neither supplies an indexer adapter.
The existing `superinfer/kernels/indexer/` kernels implement the DeepSeek non-MX
candidate/decode paths, not these GLM options.

`importlib.util.find_spec` returned `None` for `deep_gemm`, `vllm`, and `flashinfer`
in both `.venv/bin/python` and the prescribed `MERGE3/.venv-gpu/bin/python`.
The vendor submodules are unpopulated. The standalone reduced kpool benchmark is
source in the tree, but testing it would not exercise a kernel the engine calls.

## Device validation and mutation evidence

Validation date: 2026-10-25. The prescribed CUDA environment ran the tests with:

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs -s tests/server/kernels/numerics/test_index_dsv4.py tests/server/kernels/numerics/test_index_glm53.py
```

Exit 0:

```text
2 passed, 4 skipped, 1 warning in 1.72s
```

Both passing cases exercise the production `MQA._topk_decode` adapter and Triton
`topk_remap`, with four rows, `k=32`, 64-token pages, distinct scores, nonmonotonic
page tables, strided logits and deliberately high scores outside the valid prefix.
Lengths are `[0, 7, 31, 495]` at width 512 and `[0, 7, 31, 8175]` at width 8192.
The first case uses one segment and the second uses the kernel's segment merge
on SM89. Both produced exact physical slots and `-1` padding. The pinned fixture
selects `topk+convert_kv_index`, so the test explicitly selects the fused option
through the adapter, as documented in its module docstring.

The three MX logits cases skip because SM89 cannot run the SM100 FP4 kernels.
The unfused top-k case skips with `No module named 'deep_select'`. These skips
establish collection and skip behavior only; their numerical bounds and mutation
sensitivity remain unverified on supported hardware. There are no GLM tests to
skip: those five rows are explicit gap proposals.

The MX layouts and call signatures were also reviewed against the existing local
DeepGEMM source at `/tmp/idxd-dg`, commit
`1fc9c66975ee322d628b3288534ca0e9ce12a64d`: it supports 12 heads, bf16 weights
with 16-byte row alignment, packed int32 UE8M0 scales, and the tested sparse
candidate dimensions. This source review is not device validation.

For the one row that runs here, a local mutation changed the adapter's call from
`input_metadata.block_tables` to `input_metadata.block_tables + 1`, feeding the
real Triton kernel a physical-page offset of one. The source was mutated in
memory at the `definitions()` read boundary, so no unowned file was edited.
The test and its reference were unchanged. Reproduction from the worktree root:

```sh
PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python - <<'PY'
from pathlib import Path
from unittest.mock import patch
import pytest

source_path = Path('deepinfer/model_executor/models/v4_modules/index_attn.py').resolve()
original_bytes = source_path.read_bytes()
original_read = Path.read_text
before = 'return topk_remap(p_sum, self.topk_tokens, topk_lens, input_metadata.block_tables, compressed_block_size)'
after = 'return topk_remap(p_sum, self.topk_tokens, topk_lens, input_metadata.block_tables + 1, compressed_block_size)'
assert original_bytes.decode().count(before) == 1
reads = []

def mutated_read(path, *args, **kwargs):
    text = original_read(path, *args, **kwargs)
    if path.resolve() == source_path:
        assert text.count(before) == 1
        reads.append(path)
        return text.replace(before, after)
    return text

with patch.object(Path, 'read_text', mutated_read):
    result = pytest.main(['-q', '-m', 'numerics', '-p', 'no:cacheprovider', '-s', '--tb=short',
                          'tests/server/kernels/numerics/test_index_dsv4.py::test_index_dsv4_index_topk_triton_topk_remap'])
assert len(reads) == 2, reads
assert source_path.read_bytes() == original_bytes
print(f'OFF_BY_ONE_PAGE: mutated adapter loads={len(reads)}, pytest exit={int(result)}, source bytes unchanged')
raise SystemExit(result)
PY
```

The mutation exits 1 with both cases failing the numerical assertion, with
`finite=True`; neither is a dependency or setup failure:

| Case | Unmodified error | Mutated error | Tolerance |
|---|---|---|---|
| `one-segment` (512) | `0.000e+00` | `6.772e-02` | `0.000e+00` |
| `segment-merge` (8192) | `0.000e+00` | `7.637e-03` | `0.000e+00` |

```text
2 failed, 1 warning in 1.74s
OFF_BY_ONE_PAGE: mutated adapter loads=2, pytest exit=1, source bytes unchanged
```

The patch context restores `Path.read_text` before exit, and the source-byte
assertion verifies that no adapter mutation persists.

After the mutation run, the prescribed device command was rerun without `-s`
and exited 0 on the unmodified adapter:

```text
2 passed, 4 skipped, 1 warning in 1.75s
```

## Acceptance and expected worker map state

Worker uniqueness command:

```sh
.venv/bin/python scripts/check_test_uniqueness.py --worker OPT-C -v
```

Exit 0, final line:

```text
kernel test map: 72 option rows, 17 covered, 55 pending, 0 gap; 17 numerics test functions; 0 errors
```

`scripts/gate.sh` exited 1 after importing 60 modules and listing 8 routes. Its
last line is:

```text
kernel test map: 72 option rows, 12 covered, 60 pending, 0 gap; 17 numerics test functions; 5 errors
```

All five errors name the implemented DeepSeek rows whose shared map status is
still `pending`. `scripts/gate.sh:29` invokes the checker without `--worker OPT-C`.
This is the expected worker-branch integration state identified in the resume
brief. The lead owns changing those five rows to `covered` and the five GLM rows
to the proposed `gap:` entries; neither the map nor the gate was changed here.

Because the gate stops before pytest, its exact pytest stage was run separately:

```sh
.venv/bin/python -m pytest -q tests/server
```

Exit 0, final line:

```text
1089 passed, 190 skipped, 1 warning in 39.11s
```

The six new collected cases all skip in the shared environment because torch
is absent. The warning in both environments is the existing Starlette/AnyIO
`BlockingPortal` deprecation. No production defect was found. The full gate is
not claimed green until the lead updates the map; the worker uniqueness check
and standalone pytest stage are green.
