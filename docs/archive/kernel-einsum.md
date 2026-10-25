# EINSUM — SM90 absorb einsum and the indexer roles

Branch `einsum`, cut from `f20532c`. Brief: `docs/brief-einsum.md`.

Upstream sources were read at the submodule pins (`git submodule status`). The worktree's `vendor/`
directories are empty, so each pin was fetched into a scratch directory:
DeepGEMM `1fc9c66975ee322d628b3288534ca0e9ce12a64d`, FlashMLA `2e5429fc5653bab6e081f09477126f731882a6a9`,
DeepSelect `bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18`. All paths below are relative to those trees.
No pin moved (D-14).

## Result

`absorb_einsum` no longer falls back to plain torch on SM90. The pinned DeepGEMM runs this
contraction on Hopper in FP8, so it is now wired as an ordered option with a precision gate. The
torch option is deleted, because no platform would select it any more.

The indexer table listed FP4 and sparse variants on SM90 that the pinned source rejects. The rows
now match the source. SM90 still runs torch for the candidate paths, because no pinned library has
an SM90 kernel for them.

## Role-by-role (DeepSeek-V4.1, SM90)

| role | SM90 kernel before | now | torch? | what was wired / changed | evidence (DeepGEMM `1fc9c66` unless noted) |
|---|---|---|---|---|---|
| `absorb_einsum` | `torch_bf16_einsum` | `fp8_einsum_bf16_out` | no | New SM90 row gated on `packed_scales=[false], granularity=[128]`. `torch_bf16_einsum` and both `attn.py` branches are deleted. The call passes recipe `(1, gran, gran)` without packed scales. | `csrc/apis/einsum.hpp:243-247`: off SM100, `bhr,hdr->bhd` runs `sm90_fp8_bmm` and asserts `gran_k == 128`. `:224`: FP8 output asserts arch 10. `csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp:283-290`: BF16 D, K-major. `csrc/apis/layout.hpp:36-42`: FP32 1x128 / 128x128 scales. `tests/test_einsum.py:128-197` runs it on SM90 at `(h, r, d) = (8, 4096, 1024)`, the V4.1 shape. |
| `index` | `fp8_fp4_mqa_logits(non-MX)` | same | no | The FP4 option drops `sm90`; the non-MX option drops `sm100`. | `csrc/apis/attention.hpp:24`: FP4 needs MX SFs. `:32`: MX SFs exactly when arch is 10. `:124-128`: SM90 needs FP8 and 32 or 64 heads. |
| `candidate_index` | `torch_candidate_mqa_logits` | same | **yes** (last resort) | `fp8_fp4_sparse_mqa_logits` drops `sm90`. | `csrc/apis/attention.hpp:380`: asserts arch 10. FlashMLA `flash_mla/flash_mla_interface.py` has no indexer-logits API. DeepSelect is top-k only (`README.md`). |
| `decode_index` page 64, no candidates | `fp8_fp4_paged_mqa_logits` | same | no | The FP4 rows drop `sm90`; the FP8 row drops `sm100`. | `csrc/apis/attention.hpp:164-165,201-202,233,272-274`: SM90 path is FP8, non-varlen, `block_kv == 64`, 32 or 64 heads. |
| `decode_index` with candidates | `torch_candidate_mqa_logits` | same | **yes** (last resort) | `fp8_fp4_paged_sparse_mqa_logits` drops `sm90`. | `csrc/apis/attention.hpp:414`: asserts arch 10. |
| `decode_index` page ≠ 64 | `torch_candidate_mqa_logits` | same | **yes** (last resort) | none | same lines as page 64 |

**Is the FP4 input path reachable on SM90?** No. `Precision.index_dtype` is `fp8` whenever the
platform lacks `fp4_mma` (`deepinfer/platform.py:resolve_precision`). DeepGEMM rejects FP4 Q without
MX scales, and rejects MX scales off SM100 (`attention.hpp:24,32`). The SM90 platform lists were
therefore wrong but harmless: static filtering already dropped those rows. They are now truthful.

Before and after, the resolver picks: SM90 `index=fp8_fp4_mqa_logits(non-MX)`,
`decode_index(64, no candidates)=fp8_fp4_paged_mqa_logits`, torch for the candidate paths;
`absorb_einsum` changes from `torch_bf16_einsum` to `fp8_einsum_bf16_out`. SM100 and Ascend
selections are unchanged (`tests/server/sm90`, `tests/server/ortho` are green, with expected values untouched).

Two side findings:
- The `index` role is table-only. Prefill without candidates calls `deep_gemm.fp8_fp4_mqa_logits`
  directly (`index_attn.py:377`), so the role is never read at runtime.
- The torch candidate paths are hot on the real checkpoint: `candidate_source_layer_id=20`,
  `candidate_block_size=8` (`tests/server/models/checkpoints/deepseek_v4_1/config.json:125-127`).

## Absorb einsum: the bound

Shape from the checked-in V4.1 config: `o_groups=8`, `o_lora_rank=1024`, group width `64/8*512=4096`,
40 layers. This is an analytic, weight-bytes-only, memory-bound model. It ignores KV traffic,
indexer/compressor weights, all-to-all and launch overhead, and assumes EP8 with uniformly random routing.

| | per layer | per decode step (40 layers) | at 4.0 / 4.8 TB/s |
|---|---|---|---|
| BF16 `Wv` (old SM90 path) | 67.1 MB | 2.68 GB | 0.67 / 0.56 ms |
| FP8 `Wv` (now) | 33.6 MB (+8 KB SFs) | 1.34 GB | 0.34 / 0.28 ms |

The BF16 `Wv` share of the weight bytes read per decode step, and what FP8 saves:

| batch | experts touched per GPU | BF16 `Wv` share | FP8 saves |
|---|---|---|---|
| 1 | 0.7 | 29.7% | 14.9% |
| 8 | 5.6 | 16.8% | 8.4% |
| 64 | 30.4 | 5.3% | 2.6% |
| 256 | 47.1 | 3.6% | 1.8% |

The torch path also kept a dequantized BF16 copy, so FP8 frees **1.34 GB of HBM per GPU**.

## Probe truthfulness

`python -m superinfer.kernels.probe` keeps its 57 kernel rows, then prints one `RoleProbe` row per
(family, platform, role, call-fact combination). Each row carries:
- `kernel`: what the engine's resolver selects;
- `last_resort_torch`: whether that kernel is a `torch_*` fallback;
- `alternatives`: the non-torch options that match the same platform, precision and facts;
- `usable`: whether the selected option is in-tree or has an `ok` probe in the same run (`null` without a device).

Without a device it reports every table platform (74 role rows here). With a device it reports
only that device's platform. Two plumbing changes:
- Rows reach the resolver through `superinfer/models/ports/h200.py::kernel_sets`, because the engine
  seam test allows deepinfer imports only in ports (the same workaround as BOOT-DRY).
- `scripts/probe_gate.py` skips role rows when it reads a JSONL file.

Today's SM90 `last_resort_torch: true` rows are `attention` (owned by ATTN), `candidate_index`, and
`decode_index` with candidates. All three have empty `alternatives`.

## Tests

- **`tests/server/kernels`: 58 → 62.**
  - `test_no_role_resolves_to_torch_while_a_non_torch_option_matches`: the brief's test, over every
    family, platform and fact combination of the real table.
  - `test_torch_ordered_before_a_real_kernel_is_reported`: a synthetic table proves the check fires.
  - `test_sm90_roles_settled_by_the_pinned_sources`: pins the SM90 kernel for each role in the table above.
  - `test_device_roles_report_the_selected_probe`: on a device, rows cover only that platform and
    `usable` follows the probe status.
  - `test_json_lines_without_torch` now also covers role rows.
- **`tests/server/sm90/test_selectors.py`:** the BF16 torch-path test is replaced by
  `test_sm90_absorb_projection_is_deep_gemm_fp8_einsum_with_block_scales`. A fake `deep_gemm.fp8_einsum`
  enforces DeepGEMM's scale-shape checks and computes the dequantized einsum. With the old recipe
  `(1, 1, gran)` it **fails**; I checked this by reverting the line.
- **`tests/server/test_probe_gate.py`:** the on-node required set gains `deep_gemm.fp8_einsum`. SM90
  now needs that row `ok`, and there is no torch fallback behind it.
- **`scripts/gate.sh`:** 921 → 925 passed, 3 skipped.

## Acceptance

```
$ scripts/gate.sh && .venv/bin/python -m superinfer.kernels.probe && .venv/bin/pytest -q tests/server/kernels
...
925 passed, 3 skipped, 1 warning in 61.74s (0:01:01)
<131 JSON lines: 57 kernel rows (no_device) + 74 role rows>
62 passed, 1 warning in 1.38s
exit 0
```

To run it, the venv needs `requirements-server.txt` plus packages no requirements file pins.
`tests/server/http/test_openapi_served.py` imports `jsonschema`, which is pre-existing and not
introduced here. Locally I installed `jsonschema==4.26.0`, `numpy==2.5.4`, `safetensors==0.8.0` and
CPU `torch==2.14.1`, matching the sibling worktrees. No dependency was added to the repo.

## LOC changed (vs `f20532c`, before this report)

10 files, +226 / −44: `kernels.toml` +24/−15, `attn.py` +2/−16, `probe.py` +69/−1, `h200.py` +19,
tests +97/−7, docs/CR +14/−4, `probe_gate.py` +1/−1.

## Needs H200

1. **Does `deep_gemm.fp8_einsum('bhr,hdr->bhd')` build and match BF16 on SM90 at the V4.1 shape, and
   what does FP8 save?** Source and the upstream test say yes. Nothing has executed it here.
   The upstream test runs `(8, 4096, 1024)` at b ∈ {4, 32, 128, 4096, 8192}. It asserts
   `diff < 1e-3` and prints `t_cublaslt / t`, the BF16-to-FP8 ratio.
   ```sh
   cd vendor/DeepGEMM/tests && timeout 10m python -c "import test_einsum as t; t.test_fp8_bhr_hdr_bhd(); t.test_bhr_hdr_bhd()"
   ```
   If it fails, revert `ea31c62`. That restores the BF16 torch path; no other file depends on it.
2. **What fraction of decode time is this einsum?** Above is only the analytic bound: ≤ 30% of
   weight bytes at batch 1, ~5% at 64. The measured fraction is `40 × t_einsum(b) / TPOT(b)`, with
   `t_einsum` from command 1 and TPOT from the boot-plan S3 serve run:
   ```sh
   timeout 3m python -m superinfer.bench serve --url http://127.0.0.1:30000 --runs 5 --warmup 1
   ```

`superinfer.bench kernels m7` still times `attn.wv_group` as a BF16 low-M projection. That row now
measures the deleted path; command 1 measures the live one.

## Merge note

The ATTN branch also edits `kernels.toml` (attention role, a new probe row) and `test_probe.py`
(57 → 58 kernel rows). The table hunks are disjoint from these. In `test_json_lines_without_torch`,
take this side and set `len(kernels) == 58`. `deepinfer/platform.py` is untouched here.

## Waiting on

None of D-3/D-6/D-12/D-15/D-16 blocked this work. The open items are the two H200 facts above.
