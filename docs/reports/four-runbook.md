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

## Run 3: the whole node plan, `scripts/node-run3.sh`

Run 3 replaced step 5's single bench with one command that runs the steps in order; for run 4 it runs twenty-two. Each step has its own timeout
and its own verdict line, and the plan goes on past a FAIL or a timeout. Steps 1–5 above and 6–8 stay as they are.
In step 5, start this instead:

```
ssh -p <port> root@<host> "cd /workspace/superinfer && export TMPDIR=/workspace/tmp CUDA_HOME=/usr/local/cuda \
  MIRAGE_SRC=/workspace/mirage MODEL_DIR=/workspace && mkdir -p \$TMPDIR && \
  NODE_T0=$T0 NODE_RUN3_BUDGET_MIN=<min> nohup bash scripts/node-run3.sh > /workspace/node-run3.out 2>&1 &"
```

It prints the plan first, then `STEP <n> <name>: …` as each step starts and ends:

| # | step | est min | timeout min | command | verdict line |
|---|---|---|---|---|---|
| 1 | setup | 25 | 35 | `node-run.sh four --setup-only` (the T+30 gate as above) | `NODE-RUN four: PASS setup: …` |
| 2 | selftest | 2 | 5 | `nvshmem-selftest.sh`; job connectivity must be 1 (P2P with atomics), or the P2P-only megakernel's init_kernel traps: without its PASS, the world-4 megakernel steps (6–13, 15, 17, 18) are SKIP naming its line | `NVSHMEM-SELFTEST:` |
| 3 | alpha | 3 | 6 | `WORLD=4 nvshmem-alpha.sh`, report `<run>/alpha-measured-4xh200.json` | `NVSHMEM-ALPHA:` |
| 4 | alpha-split | 1 | 4 | `WORLD=4 nvshmem-alpha.sh --variant split`: the oneshot allreduce (1x5120 bf16) timed as put + signal + wait only, as pack + put + wait, and whole, in one launch; it sizes how much of the in-graph allreduce is NVLink put latency (lever f: producers push their tiles, the AR task only waits and sums) | `NVSHMEM-ALPHA-SPLIT:` (after `NVSHMEM-ALPHA put`, `pack-put` and `full` lines) |
| 5 | rank-cache | 3 | 15 | `bench-eight-w4a8.sh --fetch-only --world 4` into RANK_CACHE: the rank manifests the reference checks read (in run 3 they ran before the bench had built them) | `RANK-CACHE:` |
| 6 | accept | 45 | 60 | `node-reference-check.sh --accept`: DSpark acceptance on the reference model (below); it waits for the background conversion of the backbone (below the table), which ref-full reuses. Every prompt ends in `<｜Assistant｜><think>` (THINK-CHECK); every earlier tau (run 3's 2.86, mpk-dspark4's) was measured without it, so accept runs every time, ungated, before the DSpark steps, which take its prompts and reference greedy | `DSPARK-ACCEPT:` |
| 7 | dspark | 15 | 30 | `DSPARK_BASE=1 node-dspark.sh`: the in-kernel DSpark step graph at world 4, held to MPK's own non-speculative greedy on step 6's prompts, its greedy prefix against step 6's reference (its own cap is 25) | `DSPARK-STEP:` |
| 8 | dspark-k | 22 | 40 | `node-dspark-k.sh`: the step graph again at k=4 and k=3 (`DSPARK_BASE=0`, held to step 7's non-speculative ids through `DSPARK_BASELINE`), one launch each, its own load (warm in the page cache after step 7) and compile, `DSPARK_CAP_MIN` 18 each: step(R) at R = 5 and 4 beside step 7's R = 6 and its base's R = 1 | `DSPARK-K:` (after `DSPARK-K <k>: DSPARK-STEP: …` lines) |
| 9 | dspark-profile | 15 | 30 | `node-profile.sh --dspark`: the DSpark step graph in a profiling build (MPK_PROFILE=1, DSPARK_BASE=0, 64 out, prompts 2, 4 and 6 recorded), decoded by mpk_profile per verify-and-draft pass; rank 0's raw profile kept as `raw-rank0.tar.zst` | `MPK-PROFILE dspark:` |
| 10 | prefill-skip | 45 | 65 | `node-dspark.sh` three times, `MPK_PREFILL_SKIP=0`, `=1`, then `=1` with `MPK_PREFILL_ROWS=8` (`DSPARK_BASE=0`, held to step 7's non-speculative ids, cap 20 each), then `prefill_skip_ab.py --rows`: a prefill pass before the prompt's last skipping the draft and back parts (`wire.prefill_skip`, DeepInfer's prefill_only draft) must leave every decoded id and the accept histogram as they were; 8-row prefill chunks (the target and the front at 8 rows, a verify pass still k + 1) every decoded id and the decode passes' histogram (`decode_hist`); TTFT and the 8-row plan's ITL beside, the ITL deciding whether `MPK_PREFILL_ROWS=8` becomes the default; gated by the budget like ref-full | `PREFILL-SKIP-AB:` |
| 11 | bench | 25 | 95 | `node-run.sh four --bench-only`: 2048 + 256, BENCH_WARMUP=2, `--alpha-report` from step 3 when it passed, the hang watch, the evidence; the default MoE layout, so it waits for the background TP rank cache | `NODE-RUN four:` |
| 12 | bench-ep | 25 | 45 | the bench with `MPK_MOE_LAYOUT=ep` (whole experts per rank) from RANK_CACHE, the plain `--fetch-only` | `NODE-RUN four:` |
| 13 | profile | 20 | 30 | `node-profile.sh` (a load and a compile before its first token: ~6.5 + ~5 min in run 2; its own cap is 25, so its FAIL line lands before this timeout); it keeps rank 0's raw profile as `raw-rank0.tar.zst` | `MPK-PROFILE:` |
| 14 | ref-l2 | 15 | 25 | `node-reference-check.sh` (layers 0–1, 64 in; it also installs the reference venv, tokenizers included) | `REFERENCE-CHECK:` |
| 15 | ref-l4 | 10 | 15 | `node-reference-check.sh --layers 4` (1100 in) | `REFERENCE-CHECK layers 4:` |
| 16 | index-fp4 | 8 | 20 | the FP4 indexer proof on the reference side: `node_reference.py indexcap` (torchrun, ckpt-L4, the L4 run's prompt) captures layer 2's indexer on every rank into `<run>/index-fp4`, then `index_fp4_proof.py` checks MPK's FP4 cast and partial scores exact against them; SKIP by name without ckpt-L4 or an L4 run | `INDEX-FP4-PROOF:` |
| 17 | bench-tile512 | 25 | 45 | the bench with `MPK_ALLREDUCE_TILE_COLS=512`; gated by the budget like ref-full, to make room for ref-engram | `NODE-RUN four:` |
| 18 | hop | 5 | 10 | `hop_latency --out <run>/hop`: the megakernel's per-hop handoff, world 1, a chain and a 128-wide fan | `HOP-LATENCY:` |
| 19 | ref-full | 40 | 45 | `node-reference-check.sh --full`, only if the budget still holds it and every later ungated step | `REFERENCE-CHECK full:` |
| 20 | profile-prefetch | 20 | 30 | `MPK_NEXT_PREFETCH=1 PROFILE_TAG=prefetch node-profile.sh` (patch 0046's next-layer weight prefetch, otherwise step 13's profile), then `prefetch_ab.py --off <step 13's run> --on <this run>`: per prefetched kind (q_b_proj, wv_group, o_proj, router_gate) the exec per task p50 and p90 off and on, the v41_prefetch task's own exec, and the step; gated by the budget like ref-full | `NEXT-PREFETCH-AB:` |
| 21 | bench-local | 25 | 95 | the bench with `W4A8_DIAG_LOCAL_ALLREDUCE=1`, for the collective A/B; gated by the budget like ref-full | `BENCH-eight-W4A8: … DIAG …` |
| 22 | ref-engram | 30 | 45 | `node-reference-check.sh --engram --agent agent-fnmatch`: layers 0-1 with Engram on both sides, MPK with `W4A8_ENGRAM_HOST=1` (layer 1's ~101 GB table mapped from the snapshot and pinned on the host) and the reference converting it into `ckpt-L2-engram`, on the 2373-id coding-agent prompt agent-fnmatch, after `ENGRAM-HASH-CHECK: PASS` (both sides' n-gram row ids equal); the first device run of Engram; needs 3 x 101 GB of free memory; not gated: Engram in the correctness run is the user's ask | `REFERENCE-CHECK engram:` |
| 23 | collect | 3 | 10 | `node-collect.sh final` | `COLLECT final: <md5> …` |

When setup passes, the plan starts the backbone's reference conversion in the background:
`node-reference-check.sh --convert-only`, with its log in `<run>/convert.log`. It uses only disk and RAM. The desktop
measured the release convert.py as I/O-bound: one stream at 163 MB/s cold and 255 MB/s warm, with CPU at 15-17% of
wall. That puts the 306 GB at about 20-30 min, which overlaps steps 2-6. Each conversion holds the checkpoint's
lock, so accept and ref-full wait for a running one inside their own timeouts and then find its stamp. The stamp is
written only when the conversion completes. The plan ends with the conversion's
`CONVERT: <GB> in <s> s (<MB/s> written), …` line, the node's real disk number.

Beside it starts the TP rank cache, with its log in `<run>/tp-cache.log`. The default layout's `--fetch-only` writes
the manifests into RANK_CACHE_TP (`MODEL_DIR/rank-cache-tp`). `scripts/stored_rank_cache.py` then stores each rank's
strided slices contiguously, about 28 GB per rank on disk. Each routed expert's w2 column slice is otherwise 5120
reads of 288 bytes, 157.8 M per rank. bench waits on its lock. The plan ends with its `STORED-CACHE: …` line.

After ref-l4 leaves an L4 run with a `reference.json`, the CPU act_quant experiment starts in the background
(`scripts/cpu-act-quant.sh`, FORCE_L4=1, nice 10, into `<run>/act-quant`, log `<run>/act-quant.log`). It runs L2, then
L4, each without and with the reference's activation quant side by side, then L4 again with the reference's
compressed-KV FP4 (`L4-kv-*`, SI_CPU_KV_FP4=1): about 60 min and 2 × 30 GB RSS on a
384-core node. The plan ends with its `CPU-ACT-QUANT` lines. A step may also SKIP itself, naming what it lacks
(index-fp4 without ckpt-L4).

After every step the plan prints `PULL <n> <step>: <log> <dirs>`: the step's log and the run directories it wrote
(the nested node-run, reference and profile ones). The desktop can copy them as the plan goes, without waiting for
step 23. Run 3's node vanished with 1 GB uncollected. Each step's log starts with `COMMAND: <the command it ran>`.
A file the log names stands for its directory, so accept's PULL line names `REF_HOME/runs/accept-<time>/` with
accept.json and routes.json (run 3's accept.json was never pulled). The final collect also carries
`REF_HOME/runs` as `ref-runs/`, without checkpoints.
The background jobs have no step of their own: before the summary, `PULL background: …` names convert.log,
tp-cache.log, act-quant.log and `<run>/act-quant/` (the L2, L4 and L4-kv json the act_quant scoring reads).

The estimates add up to 272 min without the five budget-gated steps (prefill-skip, bench-tile512, ref-full,
profile-prefetch, bench-local) and 427 min with them; the default budget runs 317 of them. Copying the source in and
pulling the tarball out add about 15 min. At $23.93/h that is about $132 (332 min) or $176 (442 min); at the $14.90/h
of the last France host, $82 or $110. This is longer than stage four's T+130, so size the rental to the plan. `NODE_RUN3_BUDGET_MIN`
(default 320, counted from `NODE_T0`) only decides the gated steps, prefill-skip, bench-tile512, ref-full,
profile-prefetch and bench-local, in that order: each runs when T+now, plus its estimate, plus the later steps' estimates without the other
gated ones fit in the budget. Otherwise it is `SKIP no time: …`. With the estimates met, prefill-skip starts at T+131
and needs 131 + 45 + 141 = 317; bench-tile512 would start at T+279 and need 342, ref-full (357), profile-prefetch (337)
and bench-local (342) at T+284, so at the default 320 they are skipped. When an earlier step runs long, prefill-skip goes
too, and bench-tile512 takes its place if it then fits (T+297). `NODE_RUN3_BUDGET_MIN=427` runs them all.
**Run 5, the short plan:** `NODE_T0=<boot epoch> bash scripts/node-run3.sh --run5` runs nine steps, ~185 min (about
$78 at $23.52/h with the 15 min in and out), in plan order, most valuable first and Engram last:

| step | est | timeout | why |
|---|---|---|---|
| setup | 25 | 35 | snapshot (the 600 MB/s gate), bootstrap, NODE-PREFLIGHT; starts the backbone conversion and the TP rank cache in the background |
| selftest | 2 | 5 | the megakernel steps need its PASS |
| rank-cache | 3 | 15 | the rank manifests (TP, the default layout) |
| accept | 60 | 75 | `ACCEPT_SET=all`: the six prompts and the coding-agent sessions up to 4096 ids (10 prompts x 256 ids), into `accept-all-<time>` |
| dspark | 15 | 30 | k=5 on accept's 10 prompts and reference (`DSPARK_PROMPTS=all`), its base R1 beside |
| dspark-k | 22 | 40 | k=4 and 3: step(R) at R 1/4/5/6 |
| bench | 25 | 95 | R1 ITL, 2048 + 256, TP |
| ref-engram | 30 | 45 | Engram on both sides, layers 0-1, agent-fnmatch |
| collect | 3 | 10 | the tarball |

`NODE_RUN3_STEPS="<step> ..."` picks any other subset the same way; a name not in the plan is refused.

A timeout is the step's own cap, not the plan's. Nothing in the plan destroys the instance:
the coordinator destroys it at the rented time, whatever is still running.

Step 21's evidence check refuses the DIAG console (the `faithful` row), so its nested `NODE-RUN four:` line is a FAIL.
That is expected: the step's verdict is the bench line. The A/B result is the difference between step 11's ITL and
step 21's ITL. Steps 12 and 17 are A/Bs against step 11 the same way: the MoE layout (whole experts per rank), and the
allreduce tile width.

The steps run by value, so a node that dies mid-plan has done the important ones: accept (6), the DSpark step (7), its k
sweep (8) and its profile (9), the bench (11) and its EP A/B (12), the profile (13), then the reference checks. Accept
runs first because the DSpark steps take its prompts and reference greedy; an accept dir from before 2026-10-28's
`<think>` fix (mpk-dspark4's) fails node-dspark.sh's THINK-CHECK and is not used, so do not copy one onto the node.

The end is a table with one row per step: step, status (PASS / FAIL / TIMEOUT / SKIP), estimated min, measured min,
and the verdict line. The same table is kept in `<run>/summary.tsv` as the steps end, so step 23's tarball holds
steps 1–22. The last line is `NODE-RUN3: <n> PASS, <n> FAIL, <n> TIMEOUT, <n> SKIP of 23 steps in <min> min; <run>`.
Each step's log is `<run>/<n>-<step>.log`, and the nested node-run directories sit inside the run directory. Pull
the tarball from step 23 as in step 6. If the plan is cut short before step 23, run `node-collect.sh final` by hand.

Desktop proof: `NODE_RUN_<STEP>` (for example `NODE_RUN_SETUP`, `NODE_RUN_REF_L2`, `NODE_RUN_BENCH_LOCAL`)
replaces a step's command, and `NODE_RUN3_TIMEOUT_S` sets every step's timeout. In `tests/mpk/test_node_run3.py`:

- a stubbed plan with a FAIL, a timeout and a budget too small for prefill-skip and ref-full ends
  `NODE-RUN3: 18 PASS, 1 FAIL, 1 TIMEOUT, 3 SKIP of 23 steps`;
- with `--cpu`, the real setup fails at the T+30 gate naming the cards. Both real benches fail by name in the bench's
  preflight, and the plan still runs every step after them.

### Steps 14, 15 and 19: reading the reference check

`scripts/node-reference-check.sh` compares MPK world 4's greedy ids with DeepSeek's own reference implementation
(`inference/` of the release repo at 1bae0e10, sha256-pinned), on the same 4 GPUs one after the other. MPK runs
`single_card bench --layout 4` on a fixed tokenized prompt (W4A8_PROMPT_IDS) for 32 ids, with Engram dropped and,
below 40 layers, `W4A8_DIAG_LAYERS=N`. The reference model is cut the same way, converted from the snapshot by the
release `convert.py` (MP=4), and fed MPK's ids one at a time. Each step records the reference's fp32 top-5 and where
MPK's id stands in it. By hand, from `/workspace/superinfer`:

```
bash scripts/node-reference-check.sh               # step 14: layers 0-1, 64 in
bash scripts/node-reference-check.sh --layers 4    # step 15: + layers 2-3 (compressed, ratio 2) and the indexer, 1100 in
bash scripts/node-reference-check.sh --full        # step 19: the 40-layer backbone, 1100 in (30 min cap)
bash scripts/node-reference-check.sh --layers N    # a bisection cut, any N <= 40 (1100 in from N = 3)
```

Defaults: `REL=/workspace/DeepSeek-V4.1-Flash-1017`, `RANK_CACHE=/workspace/rank-cache`, and
`REF_HOME=/workspace/ref-check`, which holds the reference venv, its code, the converted shards and `runs/`. The
first run installs the venv (torch 2.10.0+cu128, tilelang 0.1.12) and prints `setup: <s> s`. That time is outside the
cap. `--full` refuses unless the cgroup memory limit and MemAvailable are at least 400 GB and REF_HOME has 320 GB free
(the converted backbone is ~306 GB, 76.5 GB per rank).

A PASS line looks like this:

```
REFERENCE-CHECK: PASS 2 layers, 64 in 32 out: ids equal 32/32 (matched prefix 32), near ties 0 [], MPK id in the
reference top-5 32/32, max logit deficit 0.000 at step 0 (...), mean log-prob of MPK's ids ... vs the reference
argmax ...; tol 1.0[; SwiGLU inputs over the clamp 10 (both sides clamp: the reference, MPK's E2) at N steps [...]]
```

PASS means that at every step, MPK's id is the reference's argmax, or a near tie: the reference ranks it lower, but
within 1.0 fp32 logit of its top. That tolerance was fixed before any run. The two sides differ by construction: the
reference quantizes activations to FP8, runs FP4 experts and an fp32 head; MPK runs W4A8 on bf16 activations, a bf16
head, and sums bf16 partials over NVLS. Read these numbers even on a PASS:
- the matched prefix (free-running agreement);
- the near-tie steps;
- the max deficit.

A numeric FAIL names the first step past the tolerance: `FAIL step S: MPK <id>, reference top [...]`. The other FAIL
lines are infrastructure, not numerics; the log named in the line says why:
- `the reference files did not fetch` / `the reference venv did not install` / `the prompt did not tokenize`;
- `the MPK run: <the bench's line>`;
- `no first_ids`;
- `the reference conversion`;
- `the reference run`;
- `no release snapshot` / `no W4A8 rank shards`;
- the memory/disk refusals.

The run directory is `REF_HOME/runs/L<N>-P<prompt>-<time>/` and holds:
- `prompt.json`;
- `mpk/` (the bench console and rank logs, `report.jsonl`);
- `mpk-ids.json`;
- `convert.log`;
- `reference.log`;
- `reference.json` (per step: the top-5 ids and logits, MPK's id, rank, logit and log-prob, and the max gate and |up|
  before the clamp).

Where a numeric FAIL points, by the first cut that fails:

| fails first | what it adds over the cut before | suspects |
|---|---|---|
| step 14, 2 layers | (nothing) | embedding, the hc trunk, sliding-window attention (store, gather, split/merge, q RoPE), MoE + shared expert + SwiGLU clamp, the allreduces, the head and the world-4 argmax |
| step 15, 4 layers | layers 2-3 | the ratio-2 compressor and its state ring, the indexer (index_logits, index_topk; at 1100 in, more than 512 candidates, so the selection branch runs), the compressed half of the gather |
| step 19, full | layers 4-39 | ratio-2 layers 4-19, ratio-1 layers 20-39, the later index sources (8, 14, 20, 24, 28, 32, 36) and the layers reusing their selection; bisect by hand: `--layers 20` (ratio 2 only) vs `--layers 21` (the first ratio-1 layer), then halve the failing side |

A cut converts only its own tensors, and the MPK side recompiles for each cut, so each bisection step is a full
run under its own 10 min cap. On a FAIL, the line also gives that step's gate max and |up| max. A step whose SwiGLU inputs exceed the clamp is not a cause by itself, since both sides clamp
now. If such a step diverges, it is worth comparing the clamp sites.

`--full --dspark` adds a DSpark run on the same prompt (DSPARK_CMD; by default `execute-dspark.sh --device --layout
4`). Its ids must equal the greedy ids exactly, and it prints acceptance and tokens/step per k
(`REFERENCE-CHECK dspark: …`). It is not in run 3's plan: the device DSpark step does not exist yet, so it would FAIL
on the executor's REFUSED line.

### Step 6: DSpark acceptance (tau) on the real model

The 700 tok/s gate is tau, the ids a verify step commits. This step measures it without the in-kernel spec decode,
on the release's own model and draft. `node-reference-check.sh --accept` loads DeepSeek's reference model whole:
the 40-layer backbone (converted in the background after setup, kept for step 19), Engram dropped as MPK drops it, and the 3 DSpark
draft layers. The draft layers are `mtp.0-2` in the 48 shards we download, about 5 GB, converted to
`REF_HOME/ckpt-mtp`. The step needs the same 400 GB memory and 320 GB disk as `--full`, and no MPK or NVSHMEM.
It runs six prompts: prose, code, math, JSON, and English and Chinese chat (in the tokenizer's `<｜User｜>` /
`<｜Assistant｜>` tokens; a chat prompt is left out, by name, when they are missing). Each is decoded greedy for
ACCEPT_OUT (256) ids. At every position p, the release's `forward_spec` proposes its block from p: main_proj
over the layer 37-39 inputs, the 3 draft layers over `[t(p+1), noise × 4]`, and the Markov head chaining greedy.
Every position enters the draft's window, as a commit of a+1 rows does with `dspark_accepted`. The speculative loop
then replays over those blocks: from the last committed id, take the block's first k, accept the prefix equal to
greedy, and commit it plus one.

```
DSPARK-ACCEPT: k=1 tau=<x> per-token=<p> over <n> steps
DSPARK-ACCEPT: k=2 ...
DSPARK-ACCEPT: k=4 ...
DSPARK-ACCEPT: k=5 ...
DSPARK-ACCEPT: PASS 6 prompts, 1536 greedy ids, block 5; tau k=1 …, k=5 …; per prompt (k=1, 2, 4, 5) prose …/…/…/…;
  …; 700 tok/s needs a step <= k=1 … ms, …; first draft = the next id <f>, = its input <f>
```

How to read the lines:
- **tau** is the mean ids per step (accepted + 1).
- **per-token** is accepted / (accepted + rejections), the chance that each further draft holds.
- **700 tok/s needs a step <= tau / 700 s.** The brief's step budget is 4.9 ms at tau 3.4.
- **k=8 cannot run.** The release's draft proposes `dspark_block_size` = 5 ids per call, so ACCEPT_K above 5 prints
  `k=8 not run: …`. A k past 5 would need a second draft call per step, which this draft was not trained for.
- **The two `first draft` rates check the position convention.** The first draft should equal the next greedy id
  (the k=1 acceptance). If it instead equals its own input id, the blocks are off by one and the tau values mean
  nothing.

FAIL lines are infrastructure only:
- `the prompts did not tokenize`;
- the conversion;
- `the reference DSpark run (log …)`: a tensor in neither checkpoint, or one that is extra;
- the memory/disk refusals.

There is no tau threshold here: the step measures it. The per-step ids and blocks (and the confidence head's raw
scores, for a confidence-capped policy later) are in `REF_HOME/runs/accept-<time>/accept.json`. `node_reference.py
tau --result accept.json --k …` replays any k offline. Caveat: the reference is FP8 act-quant + FP4 experts. MPK's
W4A8 target can rank close ids differently, so its tau can differ a little; the in-kernel run measures that.

## The desktop rehearsal

```
MODEL_DIR=$TMPDIR/si-noderun NODE_RUNS=$TMPDIR/si-noderun/runs bash scripts/node-run.sh four --cpu
```

→ `NODE-RUN four: FAIL T+30 gate: setup exited 1 without NODE-PREFLIGHT: PASS: PREFLIGHT-NODE four: FAIL (FAIL rows:
tools, disk, python-deps, mpi, compile-paths, gpus, fabric)`. `--cpu` downloads, installs and builds nothing, so the
shared venv is left as it is. `tests/mpk/test_node_run.py` covers the other stops: past setup the bench runs capped
and fails with `FAIL cards: 0 visible, require exactly 4`; a setup still running at T+30 is stopped by name; a start
after T+30 is refused before setup.
