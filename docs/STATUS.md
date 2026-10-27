# STATUS — MPK V4.1 gates

Measured on `lead3-ready16` at `222fcb7` (`lead3-main2` `ade137a` + merge of `o55-launch` `cadf007`), 2026-10-27 09:30-09:45 CST.
Worktree `/data/tmp/wt-ready16`. Environment: `PYTHONPATH=. SUPERINFER_RUN_GPU=0 CUDA_VISIBLE_DEVICES=`, `CUDA_HOME=~/.cache/superinfer/cuda-12.8`, `LD_LIBRARY_PATH=$CUDA_HOME/lib64`, `.venv` linked to the main checkout's venv.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `901` wired, `unwired=0`, `plan_gaps=0`, `refused=true` (Engram) | every plan op mapped or named | PASS | 222fcb7 | 09:41 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 222fcb7 | 09:39 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 222fcb7 | 09:39 |
| G4 two real adapters | tracked-python `fake` `0`; portable `155 passed, 451 deselected` in 108.28 s; targeted `38 passed` in 92.41 s (`test_launch`, `test_bench_eight`, `test_tma_native_plan`) | fake 0, portable green | PASS | 222fcb7 | 09:44 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | 222fcb7 | 09:42 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 7.95 s | one HTTP request returns prompt-dependent ids | PASS | 222fcb7 | 09:43 |
| G7 device smoke | plan half implied by the native build: `bash scripts/build-mirage-native.sh` exit `0`, `libz3.so.4.16` now installed beside the core, `core.cpython-312...so` 10,774,840 B, honest codegen check passes | tokens return and peak stays under 0.85 x 141 GB | BLOCKED: needs a card | 222fcb7 | 09:40 |
| G8 measured run | `scripts/bench-eight-w4a8.sh` now carries `LAUNCH_CAP_MIN` (default 90) and refuses a rank cache inside `W4A8_LOCAL_DIR` | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card | 222fcb7 | 09:40 |

## Notes that change a decision

- The native build is green on this line because of `ab5d2ea` (honest check after the install, repo interpreter) plus `cadf007` (ship `libz3.so.4.16` beside the core; the 8xH200 node's own z3 4.15 failed the import). `main` at `4f6ecce` still lacks both, so `main` alone builds red. The window closed at 06:30 CST; `main` stays red until the next window at 05:00 CST.
- The two build fixes collided in `scripts/build-mirage-native.sh`. Resolved to one honest check after the install with the repo interpreter; the duplicate trailing check `cadf007` added was dropped.
- `o55-launch` brings `scripts/launch_guard.py` (envelope/credit/deadline/convert/evidence per stage), `preflight-desktop.sh`, `preflight-node.sh`, `merge-branch.sh`, `docs/owners.tsv`, and two new test files. Its `credit` subcommand refuses to start a stage below 1.25 x the money envelope: the last 8-card run ended at $0.00 mid-run.
- `o55-launch` also changes the rank fetch from copy to symlink into the source snapshot (0 B copied) and refuses a `--model` cache inside `W4A8_LOCAL_DIR`, after the cache doubled the snapshot to 968 GB on the node.
- Uncommitted and not merged: `/data/tmp/wt-cm` (`codex-manifest`) holds a competing manifest/`pread` design for the same fetch path (161 lines, 5 files, last write 08:31). Not merged; one fetch design, not two.
- Review debt cleared this cycle: `codex-audit` committed `33d1a7a` (code audit of main at 4f6ecce), `codex-crosscheck` committed `c7b76c8` (manifest crosscheck + artifact metadata). Both were stalled with their commit instruction typed into fish, not into an agent.
- The lead agent is 429 until 04:02 UTC, so this cycle's ruling is mine, not the lead's.
- ckl box (RTX 4070 Ti SUPER 16 GB, gcc 16.2.1, CUDA 13.4): unsupported environment, so its result is an environment verdict, not a code verdict.
