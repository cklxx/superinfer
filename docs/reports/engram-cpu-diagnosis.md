# CX3 task 02: Engram diagnosis before implementation

At the starting revision `6e0b568`, the release decoder has **zero Engram ops**.
`build_engram_plan` separately emits exactly `engram_hash`, `engram_gather`,
`engram_projection`, `engram_gate`. Existing CPU implementations and BF16 module
tests already exercise all four. Completing a module does not connect it to the
decoder's missing HC trunk or provide a device task.

Release config: layers `[1, 14]`, batch 1, maximum n-gram order 4, 8 heads per
order (24 gathered rows), head width 256, hidden width 5120, 4 HC streams.
Coverage uses `seq_len=2048, max_new=256`; these are single-step module shapes.
Windows are already compressed, newest first, with token vocabulary 99092.

| Op | Inputs | Outputs | Logical weights | Starting plan parameter bytes | Starting plan activation bytes |
| --- | --- | --- | --- | ---: | ---: |
| `engram_hash` | `ngram_token_ids [1,4]` | `engram_hash_ids [1,24]` | none | 0 | 56 |
| `engram_gather` layer 1 | `engram_hash_ids [1,24]` | `engram_rows [1,24,256]` | `engram.embed.weight [384006168,256]` | 196611158016 | 12336 |
| `engram_gather` layer 14 | same | same | `engram.embed.weight [384016682,256]` | 196616541184 | 12336 |
| `engram_projection` (each layer) | `engram_rows [1,24,256]` | `engram_kv [1,5,5120]` | `engram.wkv [25600,6144]` | 314572800 | 63488 |
| `engram_gate` (each layer) | `engram_hidden [1,4,5120]`, `engram_kv [1,5,5120]` | `engram_output [1,4,5120]` | `engram.q_weight [4,5120]`, `engram.k_weight [4,5120]` | 81920 | 133120 |

The starting module counts all activations as BF16, including integer IDs. For
int32 windows/IDs the actual hash input/output bytes are 16 + 96 = **112**;
gather input/output bytes are 96 + 12288 = **12384**. Projection reads 12288 and
writes 51200 bytes; gate reads 40960 + 51200 and writes 40960 bytes. These are
logical operand bytes, not measured memory traffic or temporary allocations.

The checked-in release tensor headers give these storage bytes, without loading
or downloading checkpoint data:

| Layer | Tensor | Release dtype and shape | Payload bytes |
| --- | --- | --- | ---: |
| 1 | `engram.embed.weight` | F8_E4M3 `[384006168,256]` | 98305579008 |
| 1 | `engram.embed.scale` | F8_E8M0 `[384006168,8]` | 3072049344 |
| 14 | `engram.embed.weight` | F8_E4M3 `[384016682,256]` | 98308270592 |
| 14 | `engram.embed.scale` | F8_E8M0 `[384016682,8]` | 3072133456 |
| each | `engram.wkv.weight` | F8_E4M3 `[25600,6144]` | 157286400 |
| each | `engram.wkv.scale` | F8_E8M0 `[800,192]` | 153600 |
| each | `engram.q_weight` | BF16 `[4,5120]` | 40960 |
| each | `engram.k_weight` | BF16 `[4,5120]` | 40960 |

The table has **per-row, 32-column scales**, whereas the projection has 32x32
block scales. Packed table totals are 101377628352 and 101380404048 bytes;
each packed projection totals 157440000 bytes. Applying the existing FP8
block-scale codec to the table would be incorrect.

| Piece | Can real CPU tensor maths prove it? | Work/remaining boundary |
| --- | --- | --- |
| `engram_hash` | Yes: seeded integer multiply/XOR/modulo with literal reference hashes, collisions and image sentinel. | Already implemented in the CPU adapter via the builder's host mapping. Correct ID byte accounting and retain real tests. This does not prepare decoder history or tokenizer compression. |
| `engram_gather` | Yes for locally owned rows: index the actual codes and per-row scales, dequantize only selected rows, preserve duplicates and mask -1. | Existing BF16 gather works. Implement release FP8 row-scale storage through ParameterMap, loader and the CPU adapter; verify a real safetensors payload and nonzero block origin. Remote rows still require `engram_nvshmem_get`. |
| `engram_projection` | Yes: flatten rows, decode projection tiles with 32x32 scales and run torch linear to BF16 KV. | Existing BF16 projection works. Admit the packed release projection through the normal loader and test against independently widened weights. |
| `engram_gate` | Yes: unweighted RMS normalization, learned q/k dot, signed sqrt, sigmoid and residual across four HC streams. | Already implemented and independently checked against NumPy. Prove it also consumes the packed gather/projection results. The decoder must supply an actual HC trunk; duplicating a single stream would not prove integration. |

CPU arithmetic cannot prove the SM90 gather kernel, the SM90 gate task, their
registration/scheduling or NVSHMEM remote-address ownership and completion.
Those implementations are absent; their acceptance needs actual SM90 execution
and an NVSHMEM peer-connected Engram group. The default release coverage refusal
must remain until the decoder has producers/consumers and the device backend has
those capabilities. No omission metadata will be removed to change the count.

Baseline command (existing venv; CUDA hidden):

```text
$ CUDA_VISIBLE_DEVICES='' SUPERINFER_RUN_GPU=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/ckl/projects/superinfer/.venv/bin/python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json
{"ops": 901, "wired": 901, "unwired": {}, "plan_gaps": {}, "refused": "MPK wiring: Engram refused: no wired n-gram hash producer or row gather; no wired engram_projection or engram_gate consumer; no SM90 engram_gather kernel, no SM90 engram_gate task; remote Engram row gathering needs the unimplemented engram_nvshmem_get capability (NVSHMEM across the Engram group with peer-connected GPUs; design target 8xH200)"}
```

At baseline `map_parameters(release_index(), build_engram_plan(config, layer=1))`
raises `DtypeMismatchError` naming `layers.1.engram.embed.weight` F8_E4M3.
Even `packed_weights=True` raises:

```text
PackedRefusalError: op engram_gather#1 weight engram.embed.weight: checkpoint tensor layers.1.engram.embed.weight is F8_E4M3, but engram_gather (glue) does not read it as a GEMM operand, so it cannot stay packed
```

Implementation will address this real release-storage gap behind the existing
port, retain the BF16 path, and add failure-sensitive tests without changing
device coverage claims. Acceptance results belong in a separate report so this
pre-implementation diagnosis remains explicit.
