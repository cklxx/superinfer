# Local DSpark post-forward graph

`VLLM_DSPARK_POST_FORWARD_GRAPH=1` enables an experimental MRV2 graph containing
LM-head projection, stock rejection sampling, request-state commit, auxiliary
projection, draft input preparation, context KV, and the complete DSpark drafter
including Markov sampling. It defaults to **off**.

This is a local capture prototype, **not** the complete device-owned step in
[DESIGN.md](DESIGN.md). Target forward, next-target metadata, staging copies,
output delivery and the scheduler still run separately. No throughput improvement,
H200 support, or gap-free verify-to-verify execution is claimed.

## Supported configuration

The initial gate deliberately accepts only the configuration exercised locally:

- SM89 CUDA, BF16 Qwen3 target and Qwen3 DSpark draft, no quantization.
- Eager target execution, FlashAttention 2 draft attention, fixed k=5.
- `max_num_seqs=1`, TP/DP/CP=1, no adaptive verification.
- No offload, sleep mode, LoRA, connectors, or custom sampling extensions.
- Decode steps with all five drafts; no grammar, logprobs or logits processing.
  Greedy temperature 0 and sampling temperature 1 without filtering qualify.
  Other temperatures, penalties, top-k/top-p, and prefill use the stock path.

An unsupported configuration logs a warning and retains stock execution. A
request that does not qualify takes the stock path for that step. The next
qualifying request can reuse the graph with refreshed inputs. Capture errors are
not swallowed: CUDA capture failures may leave the CUDA context unusable.

The first qualifying step warms the operation sequence. The second captures and
replays it on a dedicated stream. Inputs have persistent storage; rotating
read-only UVA buffers are copied to device storage before replay. Replay waits
for the prior output-copy stream before overwriting graph outputs. Graph scratch
uses a private pool allocated after startup profiling; reserve headroom rather
than assigning all available memory to KV cache. The graph is released at runner
shutdown.

## Checkpoints and local runtime

| Item | Revision | Safetensors bytes |
| --- | --- | ---: |
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | 8,044,982,000 |
| `deepseek-ai/dspark_qwen3_4b_block7` | `3457dff1417cb84927f6098a5fcb7cee85c934b7` | 2,786,273,970 |

MODEL download sum: 10,831,255,970 bytes / 2^30 = 10.087393 GiB, plus tokenizer
and configuration files. This is not a VRAM measurement: equal target/draft
embedding and head weights can share storage, and fused context-KV weights add
storage. MEASURED stock loading reported 8.76 GiB; the pair generated successfully
on the RTX 4070 Ti SUPER. The local logs are under `/data/tmp/si-spec-runtime/`.
All four safetensors files matched the pinned repository LFS SHA256 values.

Use the pinned image from `superinfer/pins.yaml`, not a locally installed vLLM.
On the development box, `/data/tmp/img/run-in-image.sh` launches the verified
rootfs without Docker. Its uv-created runtime environment is
`/data/tmp/si-spec-runtime/.venv`; scripts run with `-I`. Additional local launch
environment:

```bash
export PYTHONSAFEPATH=1
export TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_GPU_SYNC_CHECK=error
export HF_HUB_OFFLINE=1
```

`PYTHONSAFEPATH` also protects vLLM registry subprocesses from importing the
unbuilt checkout at their working directory. The Triton path locates the bound
host driver libraries; the image's linker cache does not list them. Image file
and package RECORD verification passed. The rootfs does not contain `nvidia-smi`,
so host GPU/driver facts were recorded separately.

## Black-box gate

The smallest useful check is actual generation: sampler-only unit tests would
miss stale auxiliary activations, KV metadata or a duplicated state commit. The
existing nearby spec-decode suites focus on kernels or different speculator
architectures; the reproducible local gate lives in `superinfer/bench/spec_graph.py`.
It uses real weights and public `LLM.generate` outputs, comparing exact IDs and
all detailed per-request acceptance records. A read-only worker RPC counter
ensures the enabled run actually replayed the graph instead of silently falling
back. Callable RPC requires `VLLM_ALLOW_INSECURE_SERIALIZATION=1`; use that only
for this trusted local test, not an exposed service.

Run inside the pinned runtime after `bash superinfer/align/node_check.sh --overlay`
reports `ALIGN-NODE PASS`. Set `TARGET`, `DRAFT`, and `OUT` to mounted local paths;
use the runtime `.venv/bin/python` below, not system Python:

```bash
export TMPDIR=/data/tmp
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
for mode in block synthetic; do
  VLLM_DSPARK_POST_FORWARD_GRAPH=0 .venv/bin/python -I \
    superinfer/bench/spec_graph.py --target "$TARGET" --draft "$DRAFT" \
    --mode "$mode" --output "$OUT/$mode-off.json"
  VLLM_DSPARK_POST_FORWARD_GRAPH=1 .venv/bin/python -I \
    superinfer/bench/spec_graph.py --target "$TARGET" --draft "$DRAFT" \
    --mode "$mode" --output "$OUT/$mode-on.json" \
    --compare "$OUT/$mode-off.json"
done
```

Each mode uses three sequential requests, different seeds, and 128 output tokens
per request. Synthetic acceptance uses configured length 3.51; this is not a
measurement of model acceptance quality. EOS is ignored to fix the output length;
EOS/string stopping and scheduler run-ahead are not validated by this gate.

MEASURED packed no-git overlay checks matched all IDs and detailed acceptance
records in both modes: block replayed 84 times and synthetic replayed 110 times.
Sources: `packed-{block,synthetic}-{off,on}.{json,log}` under
`/data/tmp/si-spec-runtime/`; each runtime log includes `ALIGN-NODE PASS` with
full pinned-package verification. The separate `packed-no-git.log` check used
`ALIGN_SKIP_PACKAGES=1` on copied vLLM files only (not runtime validation).
A local mutant that stopped refreshing target hidden states after warmup failed
with `Request 0: IDs or acceptance differ` (`tree-block-stale-hidden.log`), rather
than a startup or capture error. These are correctness checks, not timings.

The earlier RPC-installed experiment matched stock block and synthetic paths on
all 384 IDs per mode and detailed acceptance records (84 and 114 graph replays).
The stock target-only greedy path itself differed from stock DSpark on one prompt
at zero-based token 121; the other two prompts matched. The cause is not established.
The correctness oracle for this change is therefore the **same DSpark path with
the flag off**, not a claim that different stock execution shapes are bit-identical.

## Reuse and remaining work

The persistent-input and capture-lifecycle pattern follows upstream
[vLLM #61869](https://github.com/vllm-project/vllm/pull/61869), specifically
`post_forward_cudagraph.py` at `9a1541d118524bffb13f66d87481def3d3428556`.
That implementation captures through draft input preparation for its specialized
model state. This narrower prototype also captures the complete Qwen drafter,
reusing the existing sampler, state-update and proposal bodies without copying
those algorithms. It does not import the PR's GB300 specialized model stack.

Next steps are backend-specific support for the pinned H200 model, target and
next-step metadata capture, bounded scheduler leases, and trace-based performance
validation. Capturing eager GPU work does not eliminate that work; only measured
launch gaps or separately fused kernels can establish a speedup.
