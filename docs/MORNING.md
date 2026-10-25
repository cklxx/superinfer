# MORNING — MPK V4.1 at `main` f806608, 2026-10-26 05:04 CST. Run every command at the repo root with `.venv`.
G1 coverage: `.venv/bin/python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json` -> `ops 901, wired 805, plan_gaps {}`, 96 ops named in `UNWIRED_GLUE` (swa_kv_store 40, kv_gather 40, index_q_prep 8, kv_compress 4, index_k_store 4). PASS by the threshold; PASS is not "runs".
G2 launch path: `grep -c NotImplementedError superinfer/mpk/builders/bind.py` -> `0`.
G3 wall: `grep -rn mirage superinfer/ --include=*.py | grep -vc adapters/mirage/` -> `0` outside the adapter.
G4 two real adapters: `grep -rni fake superinfer/ --include=*.py | wc -l` -> `0`; `.venv/bin/python -m pytest -q -m portable` -> `36 passed, 112 deselected`.
G5 build env: `bash scripts/build-mirage-vendor.sh --check-env; echo $?` -> `1`, two REFUSED lines (CUDA 13.4 `dim3`, gcc 16.2.1 `target_compile_features`). On the node image it must print `ENV OK` and exit 0.
G6 CPU path: `bash scripts/run-v41-mpk.sh --dry-run` -> exit `0`, `lab/runs/mpk-*/run.jsonl` 2895 lines, `runtime: cpu`; two `/generate` calls returned 200 with `[20708,10967,19732,...]` for ids {7,8,9} and `[21907,18849,30330,...]` for {7,8,9,10}.
G6b suite: `bash scripts/gate.sh` -> exit `0` three runs in a row, `101 passed, 47 skipped`, 6 smoke PASS lines each.
G7 device smoke: BLOCKED, needs a card. On the node: `bash scripts/run-v41-mpk.sh --smoke` -> `SMOKE runtime mirage` + `SMOKE PASS` + `SMOKE launches 2`.
G8 measured run: BLOCKED, needs 8 cards.
Node first step: `bash scripts/node-preflight.sh $M` -> `NODE-PREFLIGHT: PASS`, 6 OK lines; watch `native import`.
The only code blocker left for 8xH200: the 96 front-end glue ops (`swa_kv_store`, `kv_gather`, `kv_compress`, `index_k_store`, `index_q_prep`) have no SM90 kernel. `resolve` now refuses at `swa_kv_store#5` for that reason, not for a plan gap.
Buy one H200 for the smoke, not eight. 8xH200 stays NO-GO until those 96 ops have kernels.
