# launch-n summary: the MPK engine on N ranks

Branch `launch-n`, from main `776daba`. Pushed, not merged.

## What changed

The old refusal at `superinfer/server/launch.py:161` was "MPK supports one device on one node". It is replaced by `--mpk-ranks N`.

**The cut.** `superinfer/mpk/builders/shard.py`, commit `32232ae`.
- `shard_plan(plan, N)` cuts the V4.1 plan into N contiguous pipeline shards.
- Cuts fall only where a sublayer starts: `attn_norm`, `ffn_norm` or `final_norm`. So one rank owns a layer's whole attention sublayer, and that layer's KV cache with it.
- The cuts minimize the largest shard's parameter bytes.
- What a shard receives and sends comes from the dataflow.
- `check_concatenation` refuses shards that are not the plan op for op.

**One rank in the CPU runtime.** `adapters/cpu/runtime.py`, `builders/bind.py` and `port.py`, commit `4405a05`.
- `bind_runtime(shard=, link=)` binds one rank.
- Only a binder that declares `runs_shards` accepts a shard. The CPU binder does; Mirage does not, and refuses with `NotImplementedError`.
- Each position runs down the ring:
  - Rank 0 embeds the token.
  - Each rank runs its ops and sends its shard's `sends`.
  - The last rank sends the logits back to rank 0.
- Tensors cross the link as raw bytes.

**One process per rank.** `superinfer/engine/_mpk_ranks.py`, commit `be7d12d`.
- `RankGroup` spawns rank r with shard r, on device `device + r`. Each rank maps and loads only its own tensors.
- **Rendezvous.** Each rank sends a handshake around the ring, then reports ready. The coordinator checks that every rank bound exactly its op range, within `--worker-start-timeout-s`.
- **Failure detection.** Every call waits on the control replies and every rank's process sentinel together. A rank that dies or raises fails the call with `RankFailure`.
  - The message names the rank, its pid, the call and the signal, for example: `MPK rank 5 of 8 (pid …) died during decode (killed by SIGKILL); rank 6 of 8 raised during decode: EOFError; …`.
  - The dead rank is listed first; the ranks that only saw EOF from it are listed after.
  - After a failure every rank is stopped, and every later call raises the same error.
- **HTTP path.** The engine samples rank 0's reply, and that is what `/generate` returns. After a rank dies, `/generate` returns 500 and `/health` is FAILED with the rank-naming message.

**Server.** `args.py` (`--mpk-ranks`) and `launch.py`, commit `6784020`. `--dp`, `--ep`, `--cp` and `--nnodes` stay refused for MPK.

## Numbers (CPU, tiny 4-layer synthetic checkpoint, `tests/mpk/test_ranks.py`)

| | 1 rank | 2 ranks | 8 ranks |
|---|---|---|---|
| ops per rank | 89 | 43 + 46 | 1, 11, 10, 11, 10, 11, 31, 4 |
| layers per rank | 0-3 | 0-1, 2-3 | -, 0, 0, 1, 1, 2, 2-3, head |
| tensors crossing each cut | none | `x` | `x` at every cut |
| shards equal to the single-rank plan, op for op | yes | yes | yes (89/89 equal PlanOps, indices 0..88) |
| logits rows bit-identical to one runtime (prefill + 32 decodes) | reference | 33/33 | 33/33 |
| start (spawn, load, rendezvous) | 0.02 s | 0.90 s | 1.15 s |
| decode | 5.3 ms/token | 7.4 ms/token | 9.8 ms/token |

**Rank kill.** A SIGKILLed rank raises `RankFailure` naming it in every tested case:
- 2 ranks, rank 1 killed;
- 8 ranks, rank 0, 5 or 7 killed;
- 8 ranks, rank 3 killed before the rendezvous ("died during the rendezvous (killed by SIGKILL)"; the group never starts);
- over HTTP with 2 and 8 ranks, the last rank killed: 500, then FAILED health naming the rank.

The failure is reported in about 0.04-0.35 s.

**HTTP.** `/generate` on 2 and 8 ranks returns exactly the single-rank greedy ids for three prompts, one of which stops at eos. A batch of two concurrent requests on 2 ranks also matches.

**Checks at `6784020`.**
- `pytest -q tests`: 124 passed, 73 skipped (before this branch: 109 passed).
- `-m portable`: 51 passed (before: 36).
- `wire --coverage`: still 901/901 wired, 0 plan gaps.
- `grep -rni fake superinfer/ tests/ --include='*.py'`: 0.

## The full V4.1 plan in 8 shards (planned on CPU, never run)

The plan has 901 ops and 1103.05 GB of parameters (BF16). `shard_plan(plan, 8)` gives five layers per rank, 115/114/114/105/119/110/110/114 ops:

| rank | layers | param bytes |
|---|---|---|
| 0 | 0-4 + embed | 138.88 GB |
| 1 | 5-9 | 137.56 GB |
| 2 | 10-14 | 137.56 GB |
| 3 | 15-19 | 137.54 GB |
| 4 | 20-24 | 137.56 GB |
| 5 | 25-29 | 137.55 GB |
| 6 | 30-34 | 137.55 GB |
| 7 | 35-39 + head | 138.87 GB |

## Still between this and 8xH200 (found, not changed)

1. **BF16 does not fit.**
   - Every rank needs about 138 GB of parameters, against 0.85 × 141 GB = 119.85 GB (the Mirage runtime's own limit, `HBM_FRACTION`).
   - At 8 ranks the BF16 plan needs about 15% more memory than the cards have.
   - Fitting needs the FP8/FP4 expert weights; the plan is BF16-only today (`DtypeMismatchError` in `weights.map_parameters`).
2. **The Mirage adapter takes no shard.**
   - `MirageBinder` has no `runs_shards`, so `bind_runtime` refuses a rank on CUDA with a one-line `NotImplementedError`.
   - A device rank needs a persistent kernel that starts from a received stream rather than `tokens`, and that ends by sending tensors to the next device. Neither exists among the wired tasks.
   - The CPU link moves bytes through pipes; a device link would want NCCL or a peer copy between ranks.
3. **Compressed caches cross the cuts.**
   - In the full plan, a cut also carries index_topk's `out` (1×512) and kv_compress's `kv_cache_c` (32×64×528 or 64×64×528), because later layers read the latest producer of those names.
   - From rank 4 on, a cut also carries index_k_store's `k` (64×64×128) and `k_scale` (64×64). For example, layer 20's `kv_cache_c` is read up to layer 39.
   - Moving whole caches every token would be expensive. A device run should either check whether those reads are meant to cross layers (the same open question as item 4 of `docs/glue6-fe-summary.md`), or replicate the cache producer on each rank.
   - None of this runs on CPU: the compressed layers' glue has no CPU maths, so only the tiny dense, window-only plan executes end to end.
4. **Pipeline only.** One token goes through the ranks one after another, so N ranks add memory, not speed. Tensor or expert parallelism inside a rank is not attempted.
