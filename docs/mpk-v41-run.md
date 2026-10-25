# MPK V4.1 run — serve (V41SERVE)

One command serves DeepSeek-V4.1-Flash through the MPK engine on one H200. This section is the serve
path; the builder's GPU steps (V41BUILD) belong in their own section of this file.

## Status today

| Piece | State | Proof |
|---|---|---|
| Batch boundary `MPKEngine.execute_step(list[RequestState]) -> list[TokenDelta]` | done, CPU | `tests/server/engine/test_mpk_batch_contract.py` |
| Greedy sampling per request, in the engine | done, CPU | same file, `test_execute_step_aligns_rows_and_samples_greedily` |
| Safetensors loader, one pass, zero-copy views, bytes reported | done, CPU | `tests/mpk/test_serve_path.py` |
| `--engine mpk` end to end, 8 routes, fake builder | done, CPU | `tests/mpk/test_serve_path.py` |
| One-line exit: missing checkpoint / shard / builder / `bind_runtime` | done, CPU | `tests/mpk/test_missing_checkpoint.py` |
| V41BUILD builder `build_v41_graph` | **absent** on this branch | the command below exits 1 naming it |
| Runtime that executes a GraphPlan (`bind_runtime`) | **absent everywhere** | CR-V41SERVE-1 in `docs/CHANGE-REQUESTS.md` |

Until both absent rows land, the node command below prints one line and exits 1. That line is the
expected result today; record it.

## The command

Run from the repository root (the builder is imported as `third_party.mirage_mpk.builders.deepseek_v4_1`).

```sh
cd ~/projects/superinfer
CUDA_VISIBLE_DEVICES=0 \
SUPERINFER_MPK_MAX_BATCH_SIZE=1 \
.venv/bin/python -m superinfer.server \
  --engine mpk \
  --model /data/DeepSeek-V4.1-Flash \
  --max-model-len 4096 \
  --port 30000 \
  --log-level info
```

| Setting | Value | Why |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | one GPU | MPK is one device; `MPKEngineConfig.device` is 0 |
| `SUPERINFER_MPK_MAX_BATCH_SIZE` | `1` (default) | the first builder is batch 1; raise only when the builder plans that batch |
| `--model` | `/data/DeepSeek-V4.1-Flash` | must hold `config.json`, `model.safetensors.index.json` and every shard it names |
| `--max-model-len` | `4096` | config.json says 1048576; the graph is planned for `seq_len = max_model_len` |
| `--port` | `30000` | the default; any free port |

Order of checks before anything loads (each is one line on stderr, exit 1):

1. `superinfer: checkpoint missing: /data/DeepSeek-V4.1-Flash/config.json (directory ... does not exist)`
2. `superinfer: checkpoint shard missing: /data/DeepSeek-V4.1-Flash/<shard> (k of n shards named by model.safetensors.index.json are absent)`
3. `superinfer: MPK V4.1: V41BUILD builder absent (third_party/mirage_mpk/builders/deepseek_v4_1.py not importable); ...`
4. `superinfer: MPK V4.1: V41BUILD builder has no bind_runtime() (...); no runtime executes its GraphPlan yet (CR-V41SERVE-1)`

When all four pass, startup builds the graph, binds the runtime, streams every tensor once to the device
and logs one record: `event="mpk_weights_loaded" shards=… tensors=… bytes_read=… seconds=…`.

## Requests

```sh
# ready?
until curl -sf localhost:30000/health; do sleep 5; done

# token ids, non-streaming: compare output_ids with the DeepInfer greedy run of the same ids
curl -s localhost:30000/generate -H 'X-Request-Id: v41-mpk-1' \
  -d '{"input_ids": [0, 100, 200, 300], "sampling": {"max_new_tokens": 32, "temperature": 0}}'

# first-token time and per-token latency: timestamps on each SSE line
curl -sN localhost:30000/generate \
  -d '{"input_ids": [0, 100, 200, 300], "sampling": {"max_new_tokens": 32, "temperature": 0}, "stream": true}' \
  | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done
```

Every request is sampled greedily; temperature, top_p, top_k and seed do not change the ids.

## Expected first-token time

No measured number exists. The floor below is arithmetic from
`tests/server/models/checkpoints/deepseek_v4_1/config.json`, not a measurement:

- Weights read per decode step at batch 1: routed + shared experts 7 × 3 × 5120 × 2304 × 40 layers ≈ 9.9 G
  params at fp4 ≈ 5 GB; attention and projections ≈ 4–5 GB at fp8; embedding and head ≈ 1.3 GB. About 11 GB.
- H200 HBM is 4.8 TB/s, so one step cannot be faster than ≈ 2.3 ms.
- The builder plans decode only. If `prefill` runs the prompt through that graph one token at a time,
  first-token time ≥ prompt_tokens × step: ≈ 10 ms for the 4-token prompt above, ≈ 2.3 s for a 1000-token prompt.

Anything within 5× of the floor is a working kernel; record the ratio.

## What to record

1. `git rev-parse HEAD`, `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv`.
2. The exact command and environment above.
3. If it exits: the one stderr line, verbatim, and the exit code.
4. If it serves: the `mpk_weights_loaded` record (bytes_read, seconds), seconds from launch to `/health` 200,
   peak `nvidia-smi` memory used.
5. `output_ids` of the non-streaming request, and whether they equal DeepInfer's greedy ids for the same input
   (first divergent index if not).
6. First-token time (first SSE line minus request start) and mean inter-token gap over the 32 tokens, with the
   floor ratio from the section above.
