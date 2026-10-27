# Stage `four` runbook: the desktop side

One 4×H200 run of the release on the (4, 4, 4) cut, from the desktop. The coordinator runs every `vastai` command;
workers run none. The node does all of its work in one command, `scripts/node-run.sh four`. It stops itself at the
guard's abort points and writes everything into one run directory. Envelope (`launch_guard envelope four`):
130 min, $51.85 at $23.93/h; start only with a balance ≥ $64.81.

Every desktop shell starts with `export TMPDIR=/data/tmp` and runs from a checkout of the merged commit.

| # | Who | Step | Expected line | Abort action |
|---|---|---|---|---|
| 1 | desktop | `LAUNCH_BALANCE_USD=<balance> bash scripts/preflight-desktop.sh four` | `PREFLIGHT-DESKTOP four: PASS` | do not rent; fix the FAIL row |
| 2 | desktop | `bash scripts/package-source.sh $TMPDIR/superinfer-source.tar.gz` | `packaged commit <40 hex> tree <40 hex> -> …` | do not rent; commit or merge, repeat |
| 3 | coordinator | rent offer 45686955 (or its equal: 4×H200, ≥ 600 GB on /workspace), label `mpk-four-<YYYYMMDD>`; at once `T0=$(date +%s)` and `.venv/bin/python -m scripts.launch_guard deadline four --start $T0` | `DEADLINES four: boot at …` and the T+30 / T+120 / T+130 clock times | instance not reachable over ssh by T+10: destroy (step 8) |
| 4 | desktop | copy the source, check its md5, unpack (below) | the node's md5 = the desktop's, then the first line of `SOURCE_REVISION` = the sha from step 2 | md5 differs: do not unpack, send again; no match by T+20: destroy (step 8) |
| 5 | desktop → node | start `node-run.sh four` with `NODE_T0=$T0` (below), then follow its output | last line `NODE-RUN four: PASS <bench dir>` | `NODE-RUN four: FAIL <why>` (a hang after `[MPK INIT]` is one, by name): go to step 6, then destroy. No `NODE-PREFLIGHT: PASS` by the T+30 clock time, or no last line by T+120: destroy, whatever the node prints |
| 6 | desktop → node | `bash scripts/node-collect.sh final` on the node, pull its tarball, compare md5 on both sides (below) | `COLLECT final: <md5> …` on the node, the same md5 on the desktop | md5 differs: pull again; no match by T+125: destroy anyway; step 5's output is the record |
| 7 | desktop | `.venv/bin/python -m scripts.launch_guard evidence four $TMPDIR/four-collect/final/runs/node-run-four-*/bench-eight-w4a8-*` | `LAUNCH-EVIDENCE four: GREEN …` | no GREEN: report it as not proven; it does not delay step 8 (it runs offline) |
| 8 | coordinator | `vastai destroy instance <id> -y`, then `vastai show instances` | the id is no longer listed | hard stop at T+130: destroy, whatever is running. Every destroy, the safety timer's too, carries `-y`: without it this CLI answers its own prompt `Aborted.` and the instance keeps running |

## Step 4: copy, check, unpack

The upload from this desktop to a node ran at ~12 KB/s on instance 57932364 (2026-10-27). The 4.7 MB tarball took
~7 min, and an interrupted scp left a truncated file on the node. Check the md5 before unpacking, every time.

```
md5sum $TMPDIR/superinfer-source.tar.gz
scp -P <port> $TMPDIR/superinfer-source.tar.gz root@<host>:/workspace/
ssh -p <port> root@<host> 'md5sum /workspace/superinfer-source.tar.gz'
```

Only when the two sums are equal:

```
ssh -p <port> root@<host> 'mkdir -p /workspace/superinfer && tar -xzf /workspace/superinfer-source.tar.gz -C /workspace/superinfer && head -1 /workspace/superinfer/SOURCE_REVISION'
```

A later tree goes up as a diff on top of the first upload (~15 KB, not 4.7 MB). `<base>` is the sha in
`SOURCE_REVISION` on the node. The unpacked tree has no `.git`, and `git apply` works there all the same.

```
git diff --binary <base> <new> > $TMPDIR/four-<new>.patch && md5sum $TMPDIR/four-<new>.patch
scp -P <port> $TMPDIR/four-<new>.patch root@<host>:/workspace/
ssh -p <port> root@<host> "cd /workspace/superinfer && md5sum /workspace/four-<new>.patch && \
  git apply --check /workspace/four-<new>.patch && git apply /workspace/four-<new>.patch && \
  printf '%s\ntree %s\n' $(git rev-parse <new>) $(git rev-parse '<new>^{tree}') > SOURCE_REVISION"
```

Same rule: apply only when the md5 matches. A failing `git apply --check` means `<base>` is not what the node
holds: read `SOURCE_REVISION` again, or send the full tarball.

## Step 5: the node run

T0 is the moment of the rental (step 3), not the container's boot. Billing starts there, and `uptime` inside the
container shows the host's boot.

```
ssh -p <port> root@<host> "cd /workspace/superinfer && export TMPDIR=/workspace/tmp CUDA_HOME=/usr/local/cuda \
  MIRAGE_SRC=/workspace/mirage MODEL_DIR=/workspace && mkdir -p \$TMPDIR && \
  NODE_T0=$T0 nohup bash scripts/node-run.sh four > /workspace/node-run.out 2>&1 &"
ssh -p <port> root@<host> 'tail -f /workspace/node-run.out'
```

`nohup` keeps the run alive if the ssh session drops (a hang-up otherwise ends it with
`NODE-RUN four: FAIL interrupted by a signal …`). Reconnect with the same `tail -f`. The lines to see, in order:

- `DEADLINES four: boot at …`, the same clock times as step 3;
- `STEP setup: until T+30 (<s> s)`; the download starts in the background (`SETUP download: … of 48 shards`) while
  `node-bootstrap.sh --stage four` installs and builds;
- `PREFLIGHT-NODE four: PASS`, then `checkpoint OK (48 shards, 510286023000 bytes …)` and `NODE-PREFLIGHT: PASS`;
- `STEP bench: LAUNCH_CAP_MIN=<min> (verdict by T+120), BENCH_WARMUP=2, hang after [MPK INIT] at 600 s`; the cap is
  the time left before T+120, less 2 min, at most 90. Two warmups, not 100: the 100 × 2048+256 protocol takes about
  an hour and prints nothing until it ends;
- `BENCH: [MPK INIT] seen at T+<min> min; waiting for warmup 1/`, then the bench's `warmup 1/2: …` line;
- `OK plan: world=4 weights=w4a8 collectives/token=[81, 81, 81, 81]`, `ALPHA n/a`, then
  `BENCH-eight-W4A8: PASS … collective share of ITL n/a (no 4-rank alpha measured) …`;
- `LAUNCH-EVIDENCE four: GREEN …`, `COLLECT: bash scripts/node-collect.sh final, …`, `NODE-RUN four: PASS <bench dir>`.

The FAIL verdicts and what they mean:

- `NODE-RUN four: FAIL T+30 gate: setup exited <rc> without NODE-PREFLIGHT: PASS: <last FAIL line> (FAIL rows: …)`:
  the named preflight rows failed;
- `NODE-RUN four: FAIL T+30: setup still running at the abort point, …`: the setup was stopped at T+30;
- `NODE-RUN four: FAIL T+120 gate: <n> min left for the bench, need >= 5; …`: the setup ended too late for a capped
  bench;
- `NODE-RUN four: FAIL bench: no 'warmup 1/' line within 600 s of [MPK INIT]: the kernel hangs; …`: the bench was
  killed 10 min after `[MPK INIT]` with no first warmup (the hang of 2026-10-27,
  `docs/reports/h200x4-run-2026-10-27.md`);
- `NODE-RUN four: FAIL bench: <the bench's last line>`, or `NODE-RUN four: FAIL evidence: <the evidence line>`.

After any FAIL, copy back (step 6) and destroy (step 8). Do not debug on the clock.

## Step 6: collect, pull, check

```
ssh -p <port> root@<host> 'cd /workspace/superinfer && bash scripts/node-collect.sh final'
scp -P <port> root@<host>:/workspace/collect-final.tar.gz $TMPDIR/
md5sum $TMPDIR/collect-final.tar.gz
mkdir -p $TMPDIR/four-collect && tar -xzf $TMPDIR/collect-final.tar.gz -C $TMPDIR/four-collect
```

Compare the md5 on the `COLLECT final:` line with the desktop's. Destroy only once they are equal (or at T+125
whatever happens). The tarball holds `runs/` (the node-run directory: `node-run.txt`, `setup.log`, `download.log`,
`evidence.txt`, and `bench-eight-w4a8-<stamp>-<sha>/` with `console.txt`, `report.jsonl`, `rank-0..3.stdout`,
`topology.txt`, `plan.json`), `workspace/` (`node-run.out`, the patches, `SOURCE_REVISION`), `build/` (the native
build logs), `system/` (nvidia-smi, topology, NVLink, packages, the environment with secrets removed, ps, dmesg) and
`generated/` (the kernel sources and plans the run wrote). On 2026-10-27 the tarball was 116 MB, and the pull went
through with equal md5.

## The desktop rehearsal

```
MODEL_DIR=$TMPDIR/si-noderun NODE_RUNS=$TMPDIR/si-noderun/runs bash scripts/node-run.sh four --cpu
```

→ `NODE-RUN four: FAIL T+30 gate: setup exited 1 without NODE-PREFLIGHT: PASS: PREFLIGHT-NODE four: FAIL (FAIL rows:
tools, disk, python-deps, mpi, compile-paths, gpus, fabric)`. `--cpu` downloads, installs and builds nothing, so the
shared venv is left as it is. `tests/mpk/test_node_run.py` covers the other stops: past setup the bench runs capped
and fails with `FAIL cards: 0 visible, require exactly 4`; a setup still running at T+30 is stopped by name; a start
after T+30 is refused before setup.
