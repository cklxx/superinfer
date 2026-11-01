# Run 25 lessons for the run 26 template

Written 2026-11-01 by si-spec from the run 25 pull (`/data/tmp/run25/pull/out/out`) and the rerun chain.
Each rule names the run 25 failure it would have caught.

## 1. Stubs model the real node, not the author's assumption

Every dry-run stub declares the node facts it models. A stub that models a fact differently from the
list below is a test bug.

| Node fact (run 25, H200 Vast container, image `befccf0e…`) | What broke | Stub rule |
| --- | --- | --- |
| `dpkg -L nsight-compute-*` lists **3** paths ending `/ncu`; only `/opt/nvidia/nsight-compute/<ver>/ncu` is the top-level wrapper (exact listing was not pulled — capture it in node-facts). | rerun.sh `46adc6c7` refused on the node: the stub returned exactly one path, so the "exactly one match" check never saw the real case. The coordinator's rerun-ncu2.sh anchored the regex: `^/opt/nvidia/nsight-compute/[^/]+/ncu$`. | Stub `dpkg -L` prints all 3 real paths. Resolvers use a full anchored regex and still require exactly one match. |
| `ncu` is **not on PATH**. | Any `command -v ncu` check passes in a stub that puts it on PATH. | Stub PATH has no `ncu`; resolve the path through dpkg only. |
| NCU counters are **impossible** in Vast containers: `ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly=1`, no `CAP_SYS_ADMIN`. | The NCU phase and its rerun spent node time for no data. | Preflight reads `RmProfilingAdminOnly` from `/proc/driver/nvidia/params` and bit 21 of `CapEff` in `/proc/self/status`. If either blocks, skip the NCU phase with `NCU SKIPPED: no counter permission` before any setup. The stub must include a blocked-node case. |
| The DSpark post-forward graph is captured **lazily** during serving: the first eligible decode step warms up and the second captures (`post_forward.py` docstring, `run()`). Nothing is captured at startup. | Gates that look for the graph right after startup, or after requests that are never eligible, see no graph. | The stub server emits `Captured DSpark post-forward graph` only after ≥2 eligible decode steps of a request that passes every `run()` check: no prefill, one request, no structured output, `num_tokens == k+1`, no logits processing, no logprobs. |
| **Temperature 0.6 forces fallback.** `sampling/states.py:67–72`: `needs_logits_processing` is true for any temperature other than 0 or 1, and for non-neutral `top_p`/`top_k`/`min_p`. The post-forward graph then falls back (`reason=logits_processing`). | The shared warmup used temperature 0.6, so the capture witness failed in r2. The topology request (`topology-request.json`) also used temperature 0.6, so the topology capture could never have produced a `draft_post_forward` graph even if startup had passed. | Any request meant to exercise the post-forward graph sets temperature 1.0 explicitly, plus the neutral filters `top_p 1.0`, `top_k -1`, `min_p 0`, and penalties 1.0/0.0/0.0. Callers reject anything else before starting the server. The stub server falls back whenever these are not neutral. Note for production: client requests at temperature 0.6 skip the graph too. |
| Serving runs the **V2 model runner** (`Using V2 Model Runner`, `vllm/v1/worker/gpu/`). | The route probe patched the V1 `gpu_model_runner` and collected nothing. | The stub's serve.log contains the V2 line. Probes assert at import that the patched module is the one serving loads. |
| Pinned torch 2.13 `CUDAGraph` has a **two-stage constructor**: Python `__new__`, then native pybind `__init__(keep_graph=False)`. | Topology v1 forced `keep_graph` only in `__new__`. Native `__init__` rebuilt the graph without retention, so `instantiate()` raised and the breakable-graph cleanup hit the `markCaptureEnd` assert. | Stubs of patched torch classes copy the pinned signatures (record them with `inspect.signature` from the image rootfs). |
| Startup runs a **memory-profiling capture pass** before the real one: `profile_cudagraph_memory` → `capture_model(profile_only=True)`. It captures PIECEWISE breakable segments (with Engram eager breaks) and the largest FULL graphs. | The v1 hook crashed in this pass, not in a target graph. | Any capture hook is tested against the profiling pass and breakable PIECEWISE segments. Hooks change only the graphs they need; topology v3 retains only role candidates. |
| **agentx 1.0.12 enforces a 900 s minimum `--benchmark-duration`** (`inferencex_agentx_mvp.py`: `min_benchmark_duration_seconds=900`) unless `--unsafe-override` is passed. (Run 26 fact.) | Run 26: the setup dataset prep (`measure 60`) exited rc=1 in 4 s. The probe loads (prime 90 s, route 45 s, length and boundary 90 s) would have been rejected the same way. The run 26 dry-run fake agentx accepted any duration. The coordinator patched `shared-load.sh` on the node. | Every short agentx call passes `--unsafe-override`; the run 26 template now does. The fake agentx rejects durations below 900 s without it (and reproduces the node failure on the old stage). |
| **aiperf dataset prep and cache**: a node's first agentx run spends 180.6–259.1 s (MEASURED, runs 22–24) building the mmap dataset cache during CONFIGURING, before any request. The key covers tokenizer, dataset and settings, not URL or duration. Populate is serialized by an flock that is released if the process dies. (Run 26 fact.) | Run 26: the failed prep left the cache cold. With the warmup at temperature 1.0 capturing the graph, the prime stops at once, so the first run to pay the prep would have been the route load, which is cut at 45 s. The coordinator re-ran the prep during server startup. | The batch checks that the prep populated the cache (`agentx prep rc=0`) and logs failure loudly (`AGENTX PREP FAILED`), so the coordinator reruns the prep before the route load. Run the prep against a dead port (`127.0.0.1:9`) so it can never send requests to a live server. Zero route/length/boundary counts with a cold cache mean the load never reached the server: check `*_load.log` and `aiperf.log` for `Configuring dataset` versus `cache HIT`. |
| **Under nsys, every serving process maps two CUPTI libraries:** pip's `nvidia/cu13/lib/libcupti.so.13` (loaded by torch) and Nsight's `nsight-systems/<ver>/target-linux-x64/libcupti.so.13.4`. (Run 26 fact.) | Run 26 topology v3 retained and classified all 8 role graphs correctly, but blocked their CUPTI node IDs because of its exactly-one-CUPTI rule, so the audit reported NO DATA. The CPU stub had loaded only one CUPTI. | Pick the one `libcupti.so*` in the directory of exactly `libToolsInjection64.so` (topology r26c). Run 26b's substring rule also matched `InjectionDependencies/libToolsInjectionMemoryAllocator.so` and blocked again. Stubs model the complete Nsight 2026.3.2 file list, not a two-line excerpt. |
| **Raw reports are listed in `ARTIFACT_SHA256SUMS`, but they are only kept if pulled.** (Run 26 fact.) | Run 26 r26 and r26b: `capture.nsys-rep` (9ccca7aa…, ac6b3882…) was on the node but not in the pull, and SQLite export was skipped because the audit failed first. That leaves no node durations, so no offline join or critical path is possible. | Export runs even when the audit fails (r26c). Before destroying the node, the pull checks every file named in `ARTIFACT_SHA256SUMS` against its hash. |

Keep a `node-facts.json` per image digest, holding the dpkg listing, PATH, `/proc` permission values,
runner line and torch signatures. Build stubs from that file, not from memory.

## 2. Every handoff has a deadline, and missing it destroys the node early

Run 25: workers went idle without delivering. The node idled about 55 min (~$19, from the
coordinator's billing notes). The topology caller missed its 05:05 UTC slot, and its scripts sat
unreported until the coordinator asked at 05:21.

- The coordinator states each request as: artifact, exact command, absolute UTC deadline, and node cap.
- By the deadline the worker answers with exactly one of:
  - `READY`: SHA256 of the script and stage manifest, stage path, command, and stub PASS output; or
  - `NOT READY`: what is missing.
  A silent worker counts as NOT READY.
- The coordinator sets a timer for each deadline (ScheduleWakeup/cron, not memory). When it fires with no
  READY, the phase is dropped. If no other phase is queued, the node is pulled and destroyed early
  instead of idling to the cap.
- A worker reports each finished artifact right away, even if it is partial. Do not batch artifacts
  into one later report.

## 3. Rerun scripts

- Print the completion marker (`RERUN DONE`) only after cleanup and restore (`cleanup_batch; trap - EXIT`).
  r2's rerun.sh printed it before the EXIT cleanup, so a waiting phase could race the restore.
- Admission guards check processes and fresh output paths. They do not check marker text owned by
  another script: the NCU-completion guard in rerun3/rerun4 had to be removed when NCU was cancelled.
- Inherited `gpu_clean` kills every compute PID. A script that inherits it is valid only on a dedicated idle
  node. New callers (topology r26) refuse a busy GPU instead and never kill unowned processes.
- Give each rerun its own output, log and prep-backup suffix. Refuse when any of them already exists.

## 4. Topology capture specifically

- Every captured graph gets metadata from its live capture stack:
  - site: manager, breakable segment, compile wrapper or post-forward;
  - mode: FULL or PIECEWISE (or the post-forward private graph);
  - profiling flag, and the evidence for it;
  - the shape descriptor;
  - the manager class.
  Never infer any of these from graph names, kernel counts or capture order.
- Assign roles only to non-profiling captures:
  - `target_verify_b1_k5` only for a `ModelCudaGraphManager` FULL graph with shape 6 tokens, 1 request,
    uniform 6, no LoRA, one micro-batch;
  - `draft_post_forward` only for the post-forward graph.
  The v2 matcher checked shape alone. It would also have tagged the drafter's `DFlashCudaGraphManager` FULL
  graph if the drafter's query length is 6, which happens when `sample_from_anchor` is false.
- Implemented in si-spec critical-path-v3 (see its CONTRACT.json); still unverified on H200.

## Run 27 topology (2026-11-01)

- **The v3 hook works on H200.**
  - Audit PASS on 4 ranks.
  - CUPTI node ids and `exec_graph_id` join the same-run nsys trace exactly: 878 of 883 target nodes and 190 of 193 post-forward nodes. The unjoined nodes are event record/wait nodes.
  - The critical path came from the pulled report offline: `/data/tmp/run27/topo-offline/CRITICAL-PATH.md`.
- **`/stop_profile` can take more than 5 s under nsys.** The API server did not log "Profiler stopped." within 5 s, while nsys generated the report. Give it ≥120 s, treat a timeout as non-fatal, wait for the report to stop growing, then export (topology-r27).
- **Topology server startup under nsys: about 706 s** (run_capture start 10:11:51 → "Starting vLLM server" 10:23:36), against a 780 s budget. Budget 900 s.
- **Trace timestamps tick at 32 ns** (98% of kernel durations are multiples of 32). A full-completion edge can appear to overlap by 1–3 ticks; tolerate ≤96 ns instead of failing the whole launch.
- **Exclude the first graph launch after `cudaProfilerStart`.** It was 10.9 ms against a 6.8 ms median.
