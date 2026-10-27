# T6 smoke launch rehearsal — 2026-10-27 (Asia/Taipei)

Code fix **1ebc2b7**, on `cx2-integrate-main`, runs device-free smoke preparation before H200 inventory.
The final clean-tree command exits **3** at `preflight` / `require_h200`. Its first refusal line and final
output line are **`REFUSED device: need 1 H200, found 0`**. No `=== smoke` is reached; every rehearsal
charges **0 GPU-minutes**. No rental, release-checkpoint download, CUDA/runtime stub, device launch,
compile-only substitution, new test skip, or change to `main` was used.

The desktop inventory reports an RTX 4070 Ti SUPER, not an H200. Only `nvidia-smi` inventory was queried;
no GPU tensor or kernel was executed. Native Mirage was imported for real, with
`torch.cuda.is_initialized() == False`. This proves launch preparation, not H200 compilation or correctness.
Logs use UTC (2026-10-26T17:xxZ); this report uses the requested local date, 2026-10-27.

## Initial conditions and evidence integrity

The exact first requested command did **not** reach the device. Three pre-existing untracked briefs triggered
the clean-tree guard: exit **1**, step **preflight**, first diagnostic **`git tree is dirty:`**. Their paths were
`docs/brief-dspark-tiles.md`, `docs/brief-engram-subset.md`, and `docs/brief-ranks.md`.
They were preserved outside the checkout with SHA-256 hashes for the clean-tree runs, and restored unchanged
at the end. The clean-tree guard remains in force: a subsequent command with those files restored will need
them moved outside the checkout again. No unrelated input file was committed.

The unmodified clean-tree script then reached **`need 1 H200, found 0`**, exit **1**, step **preflight**.
Its venv imports printed nothing; its last output was a ledger line. Preserving original output verbatim and
requiring every original trace to end in a device refusal are therefore incompatible on this input state.
The original captures below are unmodified, without truncation or appended synthetic lines. All normal
**after-fix** traces end in the device refusal; intentional negative probes are recorded separately.

Two dirty-tree attempts also triggered existing T12 ledger rule (a). A later exact command returned **3**:

> REFUSED: stop rule (a): the last two smoke runs (20261026T172807Z-3d3cf97, 20261026T172839Z-3d3cf97) failed the same way: '?? docs/brief-ranks.md'. Fix it, then pass --after-fix <commit>

The baseline and first fixed run used separate `RUNS` directories, stated below; no ledger was deleted or
edited. After committing the fix, `bash scripts/run-v41-mpk.sh --smoke --after-fix 1ebc2b7` lifted that
historical rule and reached the H200 guard (3). Two subsequent runs without `--after-fix` also reached it.
Device absence is now recorded as `REFUSED`, rather than repeated device failures that poison a rehearsal.
Actual failure stop rules remain enforced by the existing tests.

## Verbatim traces

Blocks contain complete combined stdout/stderr, without the capture harness's exit label. Capture used
`bash scripts/run-v41-mpk.sh --smoke > TRACE 2>&1; rc=$?`; `$rc` was saved separately.

### First command, as found — exit 1, dirty tree

Command: `bash scripts/run-v41-mpk.sh --smoke`

```text
ledger: no stop rule applies (/home/ckl/projects/superinfer-wt/CX2/lab/runs/ledger.jsonl)
run-v41-mpk: commit 3d3cf97f57f2bb715afb21de4258b3d3c2831405  smoke run  model none  session /home/ckl/projects/superinfer-wt/CX2/lab/runs/v41-mpk-20261026T172807Z-3d3cf97
=== preflight
git tree is dirty:
?? docs/brief-dspark-tiles.md
?? docs/brief-engram-subset.md
?? docs/brief-ranks.md
STEP preflight exit=1 0s FAIL
FAILED at step preflight: ?? docs/brief-ranks.md
Logs kept: /home/ckl/projects/superinfer-wt/CX2/lab/runs/v41-mpk-20261026T172807Z-3d3cf97 and /home/ckl/projects/superinfer-wt/CX2/lab/runs/*-20261026T172807Z-3d3cf97
ledger: smoke FAIL 0 GPU-min -> /home/ckl/projects/superinfer-wt/CX2/lab/runs/ledger.jsonl
```

### Before fix, clean tree at 3d3cf97 — exit 1, H200 guard

Command: `RUNS=/tmp/cx2-smoke-rehearsal-20261027/before-runs bash scripts/run-v41-mpk.sh --smoke`

```text
ledger: no stop rule applies (/tmp/cx2-smoke-rehearsal-20261027/before-runs/ledger.jsonl)
run-v41-mpk: commit 3d3cf97f57f2bb715afb21de4258b3d3c2831405  smoke run  model none  session /tmp/cx2-smoke-rehearsal-20261027/before-runs/v41-mpk-20261026T172901Z-3d3cf97
=== preflight
commit 3d3cf97f57f2bb715afb21de4258b3d3c2831405, tree clean
index, name, compute_cap, driver_version, memory.total [MiB]
0, NVIDIA GeForce RTX 4070 Ti SUPER, 8.9, 615.71.09, 16376 MiB
need 1 H200, found 0
STEP preflight exit=1 0s FAIL
FAILED at step preflight: need 1 H200, found 0
Logs kept: /tmp/cx2-smoke-rehearsal-20261027/before-runs/v41-mpk-20261026T172901Z-3d3cf97 and /tmp/cx2-smoke-rehearsal-20261027/before-runs/*-20261026T172901Z-3d3cf97
ledger: smoke FAIL 0 GPU-min -> /tmp/cx2-smoke-rehearsal-20261027/before-runs/ledger.jsonl
```

### After the readiness fix at 1ebc2b7 — exit 3, device refusal

Command: `RUNS=/tmp/cx2-smoke-rehearsal-20261027/after-runs bash scripts/run-v41-mpk.sh --smoke`

```text
ledger: no stop rule applies (/tmp/cx2-smoke-rehearsal-20261027/after-runs/ledger.jsonl)
run-v41-mpk: commit 1ebc2b7b7f0f18142a3ffe6f2b116bd69447d784  smoke run  model none  session /tmp/cx2-smoke-rehearsal-20261027/after-runs/v41-mpk-20261026T173406Z-1ebc2b7
=== preflight
venv PASS (/home/ckl/projects/superinfer-wt/CX2/.venv/bin/python; httpx/yaml/jsonschema)
commit 1ebc2b7b7f0f18142a3ffe6f2b116bd69447d784, tree clean
port 30000 free (TCP bind)
port 30001 free (TCP bind)
NVCC_CCBIN=g++-14 (g++ is 16)
smoke tools: timeout, nvcc, host compiler g++-14 available
smoke native Mirage import PASS (CUDA not initialized)
{"path": "/tmp/cx2-smoke-rehearsal-20261027/after-runs/mpk-20261026T173406Z-1ebc2b7/checkpoint", "shards": 6, "tensors": 194, "total_bytes": 6246215008, "dtype": "bfloat16"}
smoke checkpoint PASS (6 shards, 194 tensors; headers only)
smoke full-plan Engram audit: MPK wiring: Engram refused: no wired n-gram hash producer or row gather; no wired engram_projection or engram_gate consumer; no SM90 engram_gather kernel, no SM90 engram_gate task; remote Engram row gathering needs the unimplemented engram_nvshmem_get capability (NVSHMEM across the Engram group with peer-connected GPUs; design target 8xH200)
smoke head plan PASS (5 ops; no Engram lookups; all weights mapped)
PLANNED SMOKE WEIGHTS: 2647664640 B = 2.648 GB, budget 66 GB
smoke weight budget PASS (nothing loaded)
index, name, compute_cap, driver_version, memory.total [MiB]
0, NVIDIA GeForce RTX 4070 Ti SUPER, 8.9, 615.71.09, 16376 MiB
REFUSED device: need 1 H200, found 0
STEP preflight exit=3 4s REFUSED
Logs kept: /tmp/cx2-smoke-rehearsal-20261027/after-runs/v41-mpk-20261026T173406Z-1ebc2b7 and /tmp/cx2-smoke-rehearsal-20261027/after-runs/*-20261026T173406Z-1ebc2b7
ledger: smoke REFUSED 0 GPU-min -> /tmp/cx2-smoke-rehearsal-20261027/after-runs/ledger.jsonl
REFUSED device: need 1 H200, found 0
```

### After fix, unset optional environment/default ledger — exit 3

Command: `env -u PY -u RUNS -u DEEPINFER_PORT -u MPK_PORT -u HEALTH_TIMEOUT_S -u LAB_TIMEOUT_S -u MPK_WEIGHT_BUDGET_GB bash scripts/run-v41-mpk.sh --smoke`

```text
ledger: no stop rule applies (/home/ckl/projects/superinfer-wt/CX2/lab/runs/ledger.jsonl)
run-v41-mpk: commit 1ebc2b7b7f0f18142a3ffe6f2b116bd69447d784  smoke run  model none  session /home/ckl/projects/superinfer-wt/CX2/lab/runs/v41-mpk-20261026T173510Z-1ebc2b7
=== preflight
venv PASS (/home/ckl/projects/superinfer-wt/CX2/.venv/bin/python; httpx/yaml/jsonschema)
commit 1ebc2b7b7f0f18142a3ffe6f2b116bd69447d784, tree clean
port 30000 free (TCP bind)
port 30001 free (TCP bind)
NVCC_CCBIN=g++-14 (g++ is 16)
smoke tools: timeout, nvcc, host compiler g++-14 available
smoke native Mirage import PASS (CUDA not initialized)
{"path": "/home/ckl/projects/superinfer-wt/CX2/lab/runs/mpk-20261026T173510Z-1ebc2b7/checkpoint", "shards": 6, "tensors": 194, "total_bytes": 6246215008, "dtype": "bfloat16"}
smoke checkpoint PASS (6 shards, 194 tensors; headers only)
smoke full-plan Engram audit: MPK wiring: Engram refused: no wired n-gram hash producer or row gather; no wired engram_projection or engram_gate consumer; no SM90 engram_gather kernel, no SM90 engram_gate task; remote Engram row gathering needs the unimplemented engram_nvshmem_get capability (NVSHMEM across the Engram group with peer-connected GPUs; design target 8xH200)
smoke head plan PASS (5 ops; no Engram lookups; all weights mapped)
PLANNED SMOKE WEIGHTS: 2647664640 B = 2.648 GB, budget 66 GB
smoke weight budget PASS (nothing loaded)
index, name, compute_cap, driver_version, memory.total [MiB]
0, NVIDIA GeForce RTX 4070 Ti SUPER, 8.9, 615.71.09, 16376 MiB
REFUSED device: need 1 H200, found 0
STEP preflight exit=3 4s REFUSED
Logs kept: /home/ckl/projects/superinfer-wt/CX2/lab/runs/v41-mpk-20261026T173510Z-1ebc2b7 and /home/ckl/projects/superinfer-wt/CX2/lab/runs/*-20261026T173510Z-1ebc2b7
ledger: smoke REFUSED 0 GPU-min -> /home/ckl/projects/superinfer-wt/CX2/lab/runs/ledger.jsonl
REFUSED device: need 1 H200, found 0
```

### After fix, exact command repeated/default ledger — exit 3

Command: `bash scripts/run-v41-mpk.sh --smoke`

```text
ledger: no stop rule applies (/home/ckl/projects/superinfer-wt/CX2/lab/runs/ledger.jsonl)
run-v41-mpk: commit 1ebc2b7b7f0f18142a3ffe6f2b116bd69447d784  smoke run  model none  session /home/ckl/projects/superinfer-wt/CX2/lab/runs/v41-mpk-20261026T173514Z-1ebc2b7
=== preflight
venv PASS (/home/ckl/projects/superinfer-wt/CX2/.venv/bin/python; httpx/yaml/jsonschema)
commit 1ebc2b7b7f0f18142a3ffe6f2b116bd69447d784, tree clean
port 30000 free (TCP bind)
port 30001 free (TCP bind)
NVCC_CCBIN=g++-14 (g++ is 16)
smoke tools: timeout, nvcc, host compiler g++-14 available
smoke native Mirage import PASS (CUDA not initialized)
{"path": "/home/ckl/projects/superinfer-wt/CX2/lab/runs/mpk-20261026T173514Z-1ebc2b7/checkpoint", "shards": 6, "tensors": 194, "total_bytes": 6246215008, "dtype": "bfloat16"}
smoke checkpoint PASS (6 shards, 194 tensors; headers only)
smoke full-plan Engram audit: MPK wiring: Engram refused: no wired n-gram hash producer or row gather; no wired engram_projection or engram_gate consumer; no SM90 engram_gather kernel, no SM90 engram_gate task; remote Engram row gathering needs the unimplemented engram_nvshmem_get capability (NVSHMEM across the Engram group with peer-connected GPUs; design target 8xH200)
smoke head plan PASS (5 ops; no Engram lookups; all weights mapped)
PLANNED SMOKE WEIGHTS: 2647664640 B = 2.648 GB, budget 66 GB
smoke weight budget PASS (nothing loaded)
index, name, compute_cap, driver_version, memory.total [MiB]
0, NVIDIA GeForce RTX 4070 Ti SUPER, 8.9, 615.71.09, 16376 MiB
REFUSED device: need 1 H200, found 0
STEP preflight exit=3 4s REFUSED
Logs kept: /home/ckl/projects/superinfer-wt/CX2/lab/runs/v41-mpk-20261026T173514Z-1ebc2b7 and /home/ckl/projects/superinfer-wt/CX2/lab/runs/*-20261026T173514Z-1ebc2b7
ledger: smoke REFUSED 0 GPU-min -> /home/ckl/projects/superinfer-wt/CX2/lab/runs/ledger.jsonl
REFUSED device: need 1 H200, found 0
```

## Original guard order

`PASSED` means executed. `NOT REACHED` identifies either a mode guard or the earlier stopping guard.
The failing one-H200 check is identified separately; preflight entered but did not complete successfully.

| Order | Check | State / measured evidence |
|---|---|---|
| 1 | Ledger | PASSED (0): `ledger: no stop rule applies (/tmp/cx2-smoke-rehearsal-20261027/before-runs/ledger.jsonl)` |
| 2 | Preflight entry | PASSED (entry only): `=== preflight` |
| 3 | Venv/imports | PASSED (0); original script silent. Independent import command below prints `venv imports PASS (httpx/yaml/jsonschema)`. |
| 4 | Release Engram refusal | NOT REACHED: `if [ $SMOKE = 0 ]` excludes the release-plan guard. |
| 5 | Clean tree | PASSED (0): `commit 3d3cf97f57f2bb715afb21de4258b3d3c2831405, tree clean` |
| 6 | Release checkpoint config/hash | NOT REACHED: `if [ $SMOKE = 0 ]` excludes the release checkpoint. |
| 7 | 8× H200 | NOT REACHED: `need=$(( SMOKE ? 1 : 8 ))` selects **one** for T6. That selected guard exits 1: `need 1 H200, found 0`. |
| 8 | Ports free | NOT REACHED: the one-H200 guard returns before the port loop. |
| 9 | Smoke synthetic checkpoint | NOT REACHED: failed `step preflight` prevents entering `smoke()`. |
| 10 | Weight budget | NOT REACHED: original budget is only in `mpk_row()`, excluded by the smoke dispatch; no smoke budget check existed. |

## Fixed guards, in measured execution order

Individual command/guard exit codes are distinguished from the enclosing preflight step (3 at the device).

1. **Arguments** — normal `--smoke` accepted; incompatible options exit **2**. A positional model and
   `--ref-url` were silently ignored on smoke. Now `bash scripts/run-v41-mpk.sh /tmp/does-not-exist --smoke`
   exits **2**, first line `usage: scripts/run-v41-mpk.sh ...`, before Python/ledger. The old command instead
   reached the device refusal (1). Both ignored-argument cases are covered by real-script tests.
2. **Python executable** — default path passes (0). Probe:
   `PY=/tmp/cx2-no-such-python RUNS=/tmp/cx2-smoke-rehearsal-20261027/missing-python-after bash scripts/run-v41-mpk.sh --smoke`
   exits **1**, `no python at /tmp/cx2-no-such-python (link or create .venv)`. Before: shell `No such file or directory`
   incorrectly remapped to **3** by `ledger-check ... || exit 3`. The executable check now precedes the ledger;
   other ledger errors preserve their real code.
3. **Ledger** — allowed check **0**; historical stop rule (a) **3**, quoted above. After the landed fix, three
   consecutive default-ledger rows are `REFUSED`, `gpu_min: 0.0`, failure `REFUSED device: need 1 H200, found 0`.
   A repeated hardware refusal no longer triggers rule (a). No stop rule was removed.
4. **Preflight/venv** — **PASSED (0)**: `=== preflight`, then
   `venv PASS (/home/ckl/projects/superinfer-wt/CX2/.venv/bin/python; httpx/yaml/jsonschema)`.
   Release Engram/config checks remain **NOT REACHED** under their `SMOKE=0` mode guard; they remain active for full runs.
5. **Clean tree** — **PASSED (0)**: `commit 1ebc2b7b7f0f18142a3ffe6f2b116bd69447d784, tree clean`.
   Negative measurements: supplied checkout and uncommitted fix each exit **1**, `git tree is dirty:`.
   No bypass was introduced; the fix was committed before the successful run.
6. **Ports** — **PASSED (0)**: `port 30000 free (TCP bind)` and `port 30001 free (TCP bind)`.
   Real non-HTTP listener: **1**, `port 53249 is in use or unavailable: [Errno 98] Address already in use`.
   Full `--smoke` with that listener also exits **1**, before inventory. Duplicate, zero, noninteger and 65536
   ports each exit **1**. The old HTTP-only probe returned curl **52** on a bound port and treated it as free;
   a nonresponsive listener could also hang it. Socket binding now checks availability. Probes close afterward;
   they do not reserve ports against a subsequent competing bind.
7. **Tools/host compiler** — **PASSED (0)**: `NVCC_CCBIN=g++-14 (g++ is 16)` and
   `smoke tools: timeout, nvcc, host compiler g++-14 available`. Existing compiler selection now runs before
   inventory/charging; `timeout`, `nvcc`, `g++` and the selected compiler must exist. These are availability
   checks. Desktop nvcc reports **13.4**; no H200 compilation is claimed.
8. **Real native Mirage import** — **PASSED (0)**: `smoke native Mirage import PASS (CUDA not initialized)`.
   Imports actual `persistent_kernel` and `get_configurations_from_gpu`, without calling the latter.
   Missing native artifacts are now discovered before device inventory. No installation or substitute runtime.
9. **Checkpoint** — **PASSED (0)**: real writer `--layers 4 --experts 8 --seed 0`, then
   `smoke checkpoint PASS (6 shards, 194 tensors; headers only)`. Logical tensor size **6,246,215,008 B**;
   standalone sparse fixture disk usage **4.5M**. No release checkpoint needed/downloaded. Generation moved
   out of the charged device step.
10. **Engram plan audit** — **PASSED (0)**: `smoke full-plan Engram audit: MPK wiring: Engram refused: ...`
    (complete printed line in each after trace). Standalone release preflight on this generated config exits
    **3**, correctly refusing its full decoder plan. The T6 audit records that expected refusal and independently
    checks its explicit head-only plan, which has no decoder lookups. No Engram implementation was fabricated.
11. **Head plan/map** — **PASSED (0)**: `smoke head plan PASS (5 ops; no Engram lookups; all weights mapped)`.
    Uses real checkpoint headers, builder, `head_only`, wiring resolution and parameter map. A fresh-process
    audit also passed without importing Torch or any `superinfer.mpk.adapters.mirage.runtime*` module.
12. **Weight budget** — **PASSED (0)**: `PLANNED SMOKE WEIGHTS: 2647664640 B = 2.648 GB, budget 66 GB`,
    then `smoke weight budget PASS (nothing loaded)`. Counts actual head-plan weights. Full-script low-budget
    probe below exits **1**, before inventory: `REFUSED: planned smoke weights 2.648 GB exceed the 1 GB budget; nothing was loaded`.
    Budgets `nan`, `inf`, `0`, `-1` each exit **1**, `REFUSED: smoke weight budget must be finite and positive`.
13. **Device** — real `nvidia-smi` exits **0**; selected one-H200 guard/script exit **3**, first refusal
    `REFUSED device: need 1 H200, found 0`. **8× H200: NOT REACHED** because T6 selects one card.
    The later check that the H200 must be GPU 0 (matching `CUDA_VISIBLE_DEVICES=0`) is **NOT REACHED** here,
    blocked by zero H200s; its alternate hardware configuration was not mocked.
14. **Device smoke** — **NOT REACHED**, blocked by guard 13. No invented exit code. Actual command remains
    `CUDA_VISIBLE_DEVICES=0 timeout 5m "$PY" -m superinfer.mpk.adapters.mirage.wire --smoke "$model" --tokens 8`.
    Its first Python device query is `get_configurations_from_gpu(0)` → `torch.cuda.get_device_properties(0)`.
    Required device pass lines remain `SMOKE runtime mirage`, `SMOKE PASS`, `SMOKE launches 2`; none were
    observed here. Charging starts only after the H200 guard.

## Probe commands and bug classification

The missing-interpreter, ignored-argument, port detection, device-absence ledger classification and late
CPU preparation issues above were fixed in one readiness commit and rerun. Optional environment variables
were already initialized; the unset-default trace proves no unbound-variable failure. No log-format fix was needed.

```sh
MPK_WEIGHT_BUDGET_GB=1 RUNS=/tmp/cx2-smoke-rehearsal-20261027/low-budget bash scripts/run-v41-mpk.sh --smoke
# exit 1, before nvidia-smi
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m superinfer.mpk.builders.weights --synthetic /tmp/cx2-smoke-rehearsal-20261027/syn4 --layers 4 --experts 8 --seed 0
# exit 0
.venv/bin/python -m superinfer.mpk.adapters.mirage.run_preflight --config /tmp/cx2-smoke-rehearsal-20261027/syn4/config.json
# exit 3, expected Engram refusal
.venv/bin/python -m superinfer.mpk.adapters.mirage.budget /tmp/cx2-smoke-rehearsal-20261027/syn4 --max-model-len 9 --budget-gb 66
# exit 0; full-plan mapped weights 6,230,485,376 B, not T6 head-only weights
```

Old port bug: actual listener, no HTTP/device substitute. This command exited **0**, printing
`legacy port guard: curl exit=52; guard treats port 33023 as free` and
`actual bind: errno=98 Address already in use; port is occupied`:

```sh
.venv/bin/python - <<'PY'
import socket, threading, subprocess
s = socket.socket()
s.bind(('0.0.0.0', 0)); s.listen()
port = s.getsockname()[1]
def serve():
    conn, _ = s.accept()
    conn.recv(4096); conn.close()
t = threading.Thread(target=serve); t.start()
old = subprocess.run(['curl', '-s', '--noproxy', '*', '-o', '/dev/null', f'http://127.0.0.1:{port}/health'])
t.join()
print(f'legacy port guard: curl exit={old.returncode}; guard treats port {port} as free')
probe = socket.socket()
try:
    probe.bind(('0.0.0.0', port))
except OSError as exc:
    print(f'actual bind: errno={exc.errno} {exc.strerror}; port is occupied')
finally:
    probe.close(); s.close()
PY
```

The fixed-guard regression test holds a real listener without accepting HTTP and runs the extracted actual
`ports_free()` under a 10-second timeout: guard **1**, not a timeout. Tests also measure all invalid-port cases.

Real server-parser probe (no server started), exit **0**:

```sh
.venv/bin/python - <<'PY'
import httpx, yaml, jsonschema
print('venv imports PASS (httpx/yaml/jsonschema)')
from superinfer.server.args import parse_args
for engine, extra in [('mpk', ['--mpk-max-batch-size', '1']), ('deepinfer', ['--ep', '8', '--max-num-seqs', '4', '--draft-tokens', '0'])]:
    args = parse_args(['--engine', engine, '--model', '/tmp/not-loaded', '--max-model-len', '4096', '--port', '30001', '--log-format', 'json', *extra])
    print(f'CLI {engine}: log-format {args.log_settings.format}, port {args.port} PASS')
PY
```

Printed `venv imports PASS (httpx/yaml/jsonschema)`, `CLI mpk: log-format json, port 30001 PASS`,
`CLI deepinfer: log-format json, port 30001 PASS`. Also the actual server CLI with the MPK flags and
`--log-format json --help` exited **0**. `json` is accepted; T6 itself starts no server and uses no log-format flag.

Path audit: `ROOT` derives from the script path; no absolute CX2/other-worktree path was added.
The local `.venv` is an operator-created symlink to `/home/ckl/projects/superinfer/.venv`, not a tracked
requirement/default pointing at another worktree. An absent local venv now exits 1 explicitly. Optional
`PY` overrides remain supported. The unset-environment trace proves ordinary defaults.
A relocation probe used `git archive HEAD | tar -x -C /tmp/cx2-smoke-rehearsal-20261027/relocated`.
From that directory, the real external interpreter imported `run_preflight`, asserted its source was under
`Path.cwd()` and `FIXTURE_CONFIG.is_file()`, then ran the smoke-checkpoint audit. It exited **0** and printed
`relocated tracked checkout: fixture metadata and smoke audit PASS; no .venv or native artefacts borrowed`.
Torch was not imported. A fresh node still needs documented Python/native bootstrap; untracked build
artifacts are not claimed to ship in Git.

## Validation and landing

```sh
bash -n scripts/run-v41-mpk.sh
.venv/bin/python -m pytest -q tests/mpk/test_smoke_rehearsal.py tests/mpk/test_run_preflight.py tests/server/lab/test_run_log.py
git diff --check
```

Each exits **0**. Pytest: **24 passed, 1 warning in 14.49s** (existing Starlette/AnyIO deprecation).
No new skip, substituted CUDA properties, interpreter or Mirage implementation. Only the script,
CPU preflight helper, new guard tests and this report were committed on `cx2-integrate-main`.
`main` was neither checked out nor modified; its inspected ref was `e8f0e674a115fc12b1273a0c5c4eca462c3e484e`.

Original operator briefs were restored using the preserved SHA-256 manifest:

| File | SHA-256 |
|---|---|
| `docs/brief-dspark-tiles.md` | `12d6b44a94ea986cbaadb881d1af3870ee86b267d93edb15e56351f79d3126e8` |
| `docs/brief-engram-subset.md` | `a36e663e022d86fbf2151393f51ae0834befd1b4639722a1b39610a29a2e745b` |
| `docs/brief-ranks.md` | `3754569ff8985bfccdf392db7310d20a0d8da6f465ce9b48b6f5073e34e46dfe` |
