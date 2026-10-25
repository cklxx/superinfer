# Brief — the six glue kernels that block the V4.1 MPK run (worker GLUE6)

`superinfer/mpk/builders/wire.py` maps 565 of 841 plan ops. The remaining 276 ops are six kernels, each with a written
reason why no runtime implementation exists (`wire.UNWIRED_GLUE`):

| kernel | ops | documented reason |
|---|---|---|
| attend_split | 40 | `paged_attention_split_kv_layer` registers `paged_attention_split_kv_hopper` on SM90, which no `tasks/hopper` header implements, and it attends over the paged cache, not the top-k rows |
| attend_merge | 40 | needs the split pass LSE; producer unwired |
| attn_inverse_rope | 40 | `dflash_norm_rope_layer` is RMSNorm + forward RoPE, not conjugate RoPE; only a SM100 TaskType exists |
| router_topk | 40 | V4.1 scores with `sqrtsoftplus` + `noaux_tc`; runtime has softmax/sigmoid, SM100 only |
| moe_combine | 40 | not listed |
| index_logits / index_topk | 38 + 38 | `v41_sm90_index_logits_fp8` and `v41_sm90_index_topk_merge` have no task header in the copied runtime |

Your job: for each of the six, in this order —
1. Search the copied runtime and the upstream Mirage tree (`~/projects/mirage-mpk`) for an existing SM90 (Hopper) task
   that implements the semantics. Read `tasks/hopper/*.cuh` and `runtime_header.h` TaskType list; do not trust names.
2. If one exists, register it in `wire.REGISTRARS` with a one-line note naming header file and line. Prove the mapping with
   a test that walks the plan and asserts the op is now covered.
3. If none exists, write the missing SM90 task header yourself, in `superinfer/mpk/runtime/tasks/hopper/<name>.cuh`, in the
   style of the neighbours, and add its TaskType. Say how many lines it is and what it assumes about layout.
4. Any kernel you cannot finish stays in `UNWIRED_GLUE` with the reason updated to name what is missing — never silently
   map an op to a kernel that does different maths.

Report, per kernel: covered or not, the header you used or wrote, its line count, and the coverage number after your change
(`python -c "from superinfer.mpk.builders import wire; print(len(wire.REGISTRARS))"`, plus ops covered out of 841).

Rules: do not edit `deepinfer/`. Do not weaken a test. Do not touch `bind.py`'s device launch path. Branch `glue6`.
Commit small, message names the kernel. Do not push, do not merge.
