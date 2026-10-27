# launch-n summary: the MPK engine on N ranks

Branch `launch-n`, from main `776daba`. Pushed, not merged.

## What changed

The old refusal at `superinfer/server/launch.py:161` was "MPK supports one device on one node". It is replaced by `--mpk-ranks N`.

Update (8card-design task 10): the pipeline cut below is now `--mpk-pipeline-ranks N`, a CPU tool whose ranks bind the CPU adapter only. `--mpk-ranks N` is the (N,N,N) TP/EP cut of `builders/tp_shard.py`.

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
   - The compressed layers' glue has CPU maths since the CSA/HCA reference (`adapters/cpu/runtime.py`); a pipeline cut of a compressed plan has not been run on CPU.
4. **Pipeline only.** One token goes through the ranks one after another, so N ranks add memory, not speed. Tensor or expert parallelism inside a rank is not attempted.

## Full-plan registration: 901 of 901 ops (no GPU)

`python -m superinfer.mpk.adapters.mirage.wire --register-only DIR|CONFIG` registers every op of the plan on one offline native PersistentKernel, the way `wire_plan` does, and stops before compile.
- A checkpoint directory has its tensors loaded and fused.
- A bare config.json gets uninitialized CPU tensors (`torch.empty`). Their pages are never touched: registration records only dims, strides, dtype and the address, and the released plan's 1.1 TB fits in address space but not in memory.

Environment: `CUDA_HOME=~/.cache/superinfer/cuda-12.8`, `PATH=$CUDA_HOME/bin:$PATH`, `LD_LIBRARY_PATH=$CUDA_HOME/lib`, `PYTHONPATH=$PWD:/tmp/mpknative-z3`, and the native core built with the patches 0001-0003.

**Refusal lines**

Before (HEAD `b60846b`), with the same command and both sources:
```
REGISTER-ONLY refused after 4 of 98 ops: MPK wiring: no linear task count divides 32768 output columns (96, 64 or /256)
REGISTER-ONLY refused after 4 of 901 ops: MPK wiring: no linear task count divides 32768 output columns (96, 64 or /256)
```
With only the grid fixed:
```
MPK wiring: op swa_kv_store#5 (layer 0) kernel v41_swa_kv_store_sm90 weight cos was not loaded
```
With the tables filled, the native core crashed (SIGSEGV) in `register_task` at `wv_group#10`. There was no refusal line.

After:
```
REGISTER-ONLY PASS: 98 of 98 ops registered    (~/.cache/superinfer/launch-n-syn4: 4 full-width layers, loaded)
REGISTER-ONLY PASS: 901 of 901 ops registered  (tests/server/models/checkpoints/deepseek_v4_1/config.json)
```

**What changed**

1. **Linear grid** (`wire._linear_tasks`). Width tiers:
   - **Unchanged:** every width the Mirage rule already gridded keeps its answer.
   - **256 columns a task:** a width with no 96- or 64-task grid of at most 400 columns, but divisible by 256. This is the tile the rule itself uses past 38400 columns. q_b_proj's 32768 is 128 tasks.
   - **One task:** a width under 64. linear_swapAB_hopper pads its 64-row output atom, so index_weights_proj's 32 runs as one task.
   - **Refused:** anything else, by width.
2. **RoPE tables** (`wire.v41_rope_tables`, `_Wiring.rope_table`). The five readers (swa_kv_store, attn_inverse_rope, kv_compress, index_q_prep, index_k_store) get fp32 [max_seq_length, 32] tables. The parameters now come from `plan.derived`: `rope_theta`, `compress_rope_theta` and `rope_yarn_*`. They follow DeepInfer `hugging_face/config.py` and `layers/rotary_embedding.py`:
   - A window-only layer uses base RoPE at rope_theta (the gpt-level `rope_variant "base"`).
   - A compressed layer, its compressor and its indexer use compress_rope_theta, with YaRN when the config has rope_scaling (mscale False, so unit magnitude).
   - A missing theta is refused by op name.
3. **Native fix** (`scripts/mirage-native-patches/0003-linear-swapab-view-output.patch`). wv_group writes each o_group into a `split` view of `wv`. A view has no owner op, and `register_linear_swapAB_hopper_task` dereferenced that null owner to read the output row stride, so it crashed. The view carries its parent's strides, so the patch reads them from the view.

**Not done:** compile and launch of the full plan. The Mirage join/fork task-graph rule (glue6-fe summary, item 4) runs at compile time, so registration does not test it.

**CPU RoPE, since fixed:** the CPU runtime used to apply YaRN at rope_theta on every layer. It now reads each layer's theta and variant from `plan.derived` through `superinfer/mpk/builders/v41_rope.py`, the same helper `wire.v41_rope_tables` uses. A layer whose theta is missing is refused by op name. Frequency ratio of the CPU path to DeepInfer's per pair (released config, 32 pairs):

| layer | before | after |
|---|---|---|
| 0, window (base RoPE at rope_theta 10000) | 1 at pair 0, down to 0.2067 at pair 31; 11/32 pairs wrong | 1.0 on all 32 |
| 2, compressed (YaRN at compress_rope_theta 160000) | 1 at pair 0, up to 89.25 (48.53 at pair 31); 31/32 pairs wrong | 1.0 on all 32 |

After the fix the two layer classes differ by up to 234.75x (pair 31). On the tiny checkpoint, 2 of 8 window pairs were wrong (0.53125 at pair 7). The 7,8,9 greedy ids now differ at the sixth token: 8865 before, 17094 after.

**CPU RoPE pairs, since fixed:** the CPU `_rotate` rotated NeoX halves. DeepInfer's V4.1 is interleaved (`rope_interleaved: True`, hugging_face/config.py:36 -> v4_modules/utils.py:45 `is_neox_style=False`), and so is the device (`V41_ROPE_INTERLEAVED`). `_rotate` now rotates interleaved pairs (2i, 2i + 1) for every V4.1 op (swa_kv_store, attend_split, attn_inverse_rope), so every CPU logit moved; the commit that changed it lists the expectations it updated.
