# Run 37: P0 of the pipelined MoE kernel (1×H200) — KILL

Graded in [CLAIMS record 7](../../../kernels/moe_gemm/CLAIMS.md). The pack and its frozen
rules: `/data/tmp/si-gemm-p0.tgz`, SHA256
`572ccd13ac407acd491d948ab6361c2464400f195df522a159a557390e7e7de5`. Its source is branch
`si-gemm/moe-pipeline-p0` at `ba7fb290f` (harness in
`superinfer/reports/data/p0-moe-pipeline-2026-11-03/harness/`).

The full pull is not committed: traces (38 MB), stamps (112 MB npz), `kernel_events.jsonl`
(33 MB) and the failed try 1. It is archived at `/data/tmp/si-gemm-run37.tgz`, SHA256
`e110226aeec71af871e78ac853d4257ee02703f109b5a120fa957cd90bb1afb7`. Both pull manifests verified.

| File | Content |
| --- | --- |
| `result.json` | `grade.py` output: verdict, X per arm, paired rounds, R1, secondary, gates |
| `correctness.jsonl` | eager ruled gate per checked layer (62 launches each) |
| `resources.json`, `sass_gate.json` | runtime resource gate; node-build SASS gate |
| `config.json` | run metadata, big_fuse calibration, router pilots |
| `samples.jsonl.gz` | every sample's per-layer readings (CUPTI X, stamps, R1) |
| `run.log`, `device*.log` | launcher log; clocks before and after |
| `analysis/` | stamp analyses on the raw npz: `claims.py` (consume time by claim class, fit), `late.py` (late-starting CTAs per arm), `probe_check.py` (probe vs our CTAs per SM) |

Reproduce an analysis from the unpacked archive:

```sh
/data/tmp/si-gemm-run/imgpy analysis/claims.py <pull>/out/out/p0/p0/stamps A1
```
