# V4.1 kernel matrix

One row per V4.1 role: the implemented candidates, the source of each, the measured winner, the decision. A
missing H200 measurement is `pending device` with the command that fills it. KX-microbench owns the table and
its harness (`lab/microbench.py`); each KX-<role> branch adds its row.

| role | candidates (source) | SM89 measured | H200 winner | decision |
|---|---|---|---|---|
| `index_topk` (`triton_topk_remap`) | `sglang_v2`: SGLang `python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh` @ `c00e7e12b64b587da336c4350b1d2484c7dffcd6` (Apache-2.0); `sglang_v1`: same repo and commit, `csrc/deepseek_v4/topk_v1.cuh`; `triton`: the earlier hand-written kernel, now the reference | `sglang_v2` fastest on 27/27 shapes, all exact (`artifacts/microbench-small/fused_topk_remap.json`, RTX 4070 Ti SUPER) | pending device | ship `sglang_v2` behind `superinfer.kernels.fused.topk.topk_remap`; `sglang_v1` stays selectable (`impl=`) |

## index_topk

Port: `superinfer/kernels/upstream/sglang_dsv4_topk/` (see its NOTICE). Entry point:
`superinfer.kernels.fused.topk.topk_remap(scores, k, ends, block_tables, block_size, impl="sglang_v2")`.
Acceptance: exact ids against `superinfer.kernels.fused.reference.topk_remap_np` on 100% of rows. The output is
unordered, so rows are compared sorted.

SM89 graph time, k = 512, µs (`artifacts/microbench-small/fused_topk_remap.json`):

| width | end | batch | triton | sglang_v1 | sglang_v2 |
|--:|--:|--:|--:|--:|--:|
| 8192 | 8192 | 32 | 19.10 | 8.64 | 4.33 |
| 32768 | 32768 | 32 | 51.67 | 17.86 | 8.29 |
| 131072 | 131072 | 1 | 40.48 | 115.30 | 14.06 |
| 131072 | 131072 | 32 | 156.10 | 152.66 | 17.79 |
| 262144 | 8192 | 32 | 125.20 | 8.75 | 4.28 |
| 262144 | 65536 | 32 | 188.09 | 78.79 | 11.38 |

`end` rows are deepinfer's layout: `p_sum` is `runtime_max_model_len // ratio` wide, and each row holds `end` columns.
Half of each batch uses `end * 3 // 4`. The SM90 cluster paths of `sglang_v2` (8-CTA clusters for long rows, a
30-cluster persistent pool past 30 rows) do not exist on SM89; the H200 run decides them.

Node commands (H200; the JIT build needs nvcc and tvm-ffi, which ships with flashinfer):

```sh
SUPERINFER_RUN_GPU=1 .venv/bin/python -m pytest -q tests/server/kernels/test_index_topk.py   # 3 device cases
.venv/bin/python bench/small/fused_topk_remap.py            # writes artifacts/microbench-small/fused_topk_remap.json
.venv/bin/python bench/small/fused_topk_remap.py --shapes   # the shape list, JSON, for lab/microbench.py
```
