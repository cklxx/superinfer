# Worker brief — BOOT-DRY: `--dry-run` for the real engine, and `scripts/boot-check.sh`

Branch `boot-dry`, cut from `main` at `b194c8c`. Read `docs/boot/common.md` first, then `docs/brief-boot.md`
criteria 3 and 4, `superinfer/server/{args.py,launch.py,__main__.py}`, `superinfer/models/registry.py`,
`superinfer/models/ports/{h200.py,glm53.py,kimi_k3.py,plan.py}`, `deepinfer/platform.py`
(`build_profile`, `resolve_precision`, `resolve_kernels`), `deepinfer/kernels.toml`, `docs/facts-h200.md`,
`docs/facts-models-h200.md`, and the three real configs in `tests/server/models/checkpoints/`.

## 1. `python -m superinfer.server --engine deepinfer --dry-run --model <dir> [--platform sm90]`

`--dry-run` and `--platform {sm90,sm100}` (default sm90) are CLI-only flags read from the argparse
namespace in `__main__.py`, like `--log-format` (`ServerArgs` stays frozen). `--dry-run` is valid
with `--engine deepinfer` only. Implement it in a new `superinfer/server/dryrun.py`; `__main__` exits with its code
before `build_runtime`. It honours `--ep --dp --cp --nnodes --max-model-len --max-num-seqs
--gpu-memory-utilization --model-family`. It checks, printing one line each (`OK|FAIL <check>: <detail>`):

1. `config`: `<dir>/config.json` parses; print the revision-independent sha256.
2. `family`: `resolve_family` (or `--model-family`); print family and architecture.
3. `precision`: for `deepseek_v4_1`, `build_profile(platform, checkpoint=cfg, expert_dtype=$DEEPINFER_SM90_EXPERT_DTYPE)`.
   For GLM-5.3 and Kimi-K3 the precision is port-owned: add `precision_for(family, checkpoint, platform)`
   in `superinfer/models/ports/h200.py` returning a `deepinfer.platform.Precision` derived from the
   checkpoint's real `quantization_config` (GLM: FP8 E4M3 dense/experts, 128×128 blocks, SM90-native,
   no dequant-on-load; Kimi: compressed-tensors MXFP4 group-32 routed experts → W4A16 dequant-to-BF16
   per the module docstring; everything else BF16). Unknown quantization metadata is a `ValueError`
   naming the key. Cite the config fields you read in comments; do not invent fields.
4. `kernels`: every role resolves for (platform, family, precision): `resolve_kernels` for V4.1, `profile_for` for ports.
   Print the role count and the chosen kernel per role on one line.
5. `memory`: estimate bytes per GPU from config fields only, for the given parallel layout
   (experts sharded by EP, everything else replicated per DP rank unless the engine shards it — read
   `deepinfer/hugging_face/config.py` to see what is replicated; Engram tables are sharded over the
   engram group = all ranks of the node). Include the dequant-on-load expansion the resolved precision implies
   (FP4→FP8 experts on SM90), scales, Engram tables, embeddings/head, MTP/dspark layers, and a KV
   estimate for `max_num_seqs × max_model_len` capped at the model's own limit. Print
   `MEMORY: fits|exceeds — weights <x> GB/GPU, kv <y> GB/GPU, budget <z> GB/GPU (<util> × <hbm> GB, <n> GPUs)`.
   HBM per H200 = 141 GB (`docs/facts-h200.md`). Show the per-component breakdown above that line.
   Put the arithmetic in a pure function with a unit test that checks it against a hand computation.
6. `prerequisites`: everything needed to actually serve, checked without importing it:
   `*.safetensors` + `model.safetensors.index.json` present; `tokenizer.json` present;
   `importlib.util.find_spec` (top-level names only) for `torch`, `deep_gemm`, `flash_mla`, `deep_ep`,
   `tile_kernels`, `tilelang`, `deep_select`; `spec.engine_architecture` not None (GLM/Kimi runtime
   factory is missing — name `superinfer/models/ports/worker.py`); GPU count needed vs `profile_for().min_gpus`.

Final two lines, always:

    MISSING: <item>; <item>; …        (or MISSING: none)
    DRY-RUN: CONFIG OK                (or DRY-RUN: CONFIG FAIL — <first failing check>)

Exit 0 = config OK and nothing missing; 2 = config OK, prerequisites missing; 1 = config FAIL.
It must not import torch, CUDA, triton or any native kernel package, and must not open a weight file.
Test this with a `sys.meta_path` blocker that raises on those imports while `dryrun.main([...])` runs.

## 2. `scripts/boot-check.sh` — one command, one exit code, no GPU

Runs, in order, capturing each result (do not stop at the first failure):

1. `gate` — `scripts/gate.sh`
2. `blackbox` — `$PY scripts/blackbox.py` (all 8 routes over real HTTP against the stub; written by BOOT-API)
3. `openapi` — `$PY scripts/validate_openapi.py` (written by BOOT-API)
4. `precision:deepseek_v4_1`, `precision:glm_5_3`, `precision:kimi_k3` — the dry-run on
   `tests/server/models/checkpoints/<family>` with `--platform sm90`; pass when exit is 0 or 2
   (config OK; weights are absent here by design). Print its MISSING line.
5. `fit:deepseek_v4_1@8xH200` — the same dry-run with `--ep 8 --platform sm90` must print `MEMORY: fits`.

Then one line per check (`PASS|FAIL <name>`), then exactly one of
`LOCAL-CHECK: PASS — <n>/<n> checks passed` / `LOCAL-CHECK: FAIL — <k>/<n> failed: <names>`.
Exit 0 only when every check passes. Until BOOT-API merges, the two scripts it owns are missing and
those rows fail: that is correct. Add a pytest that runs boot-check with a fake `gate`
(env `BOOT_CHECK_GATE=<cmd>` override, default `scripts/gate.sh`) so the test does not recurse into the gate.

## Owned paths

`superinfer/server/dryrun.py` (new), `superinfer/server/args.py` (parser only), `superinfer/server/__main__.py`,
`superinfer/models/ports/h200.py` (add `precision_for`), `scripts/boot-check.sh` (new),
`tests/server/test_dry_run.py`, `tests/server/test_boot_check.py`, `tests/server/test_cli.py`,
`tests/server/models/test_h200_profiles.py`.

## Acceptance

Gate green. Paste, verbatim, the dry-run output for all three real configs (`--platform sm90`, and V4.1
with `--ep 8`). On this branch V4.1 precision still fails (Engram refusal; BOOT-ENG fixes it in
parallel): report that honestly; the lead re-runs after integration. Report: `docs/reports/boot-DRY.md`.
