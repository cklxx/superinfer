// Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
// Ampere task impls
#include "tasks/ampere/argmax.cuh"
#include "tasks/ampere/embedding.cuh"
#include "tasks/ampere/merge_splitkv.cuh"
#include "tasks/ampere/reduction.cuh"
#include "tasks/ampere/silu_mul.cuh"

#ifdef USE_NVSHMEM
#include "tasks/ampere/allreduce.cuh"
// nvshmem_tile_allreduce: 63af900 includes it for blackwell only, so a world > 1 sm_90a build did not compile
#include "tasks/hopper/allreduce.cuh"
#endif // USE_NVSHMEM

// Hopper task impls
#include "tasks/cute/hopper/gemm_ws.cuh"
#include "tasks/cute/hopper/gemm_ws_cooperative.cuh"
#include "tasks/cute/hopper/gemm_ws_mpk.cuh"
#include "tasks/hopper/embedding_hopper.cuh"
#include "tasks/hopper/linear_hopper.cuh"
#include "tasks/hopper/linear_swapAB_hopper.cuh"
#include "tasks/hopper/moe_linear_swapAB_hopper.cuh"
#include "tasks/hopper/multitoken_paged_attention_hopper.cuh"
#include "tasks/hopper/rmsnorm_hopper.cuh"
#include "tasks/hopper/silu_mul_hopper.cuh"
// DeepSeek-V4.1 glue tasks (SIMT, superinfer)
#include "tasks/hopper/v41_index_hopper.cuh"
#include "tasks/hopper/v41_index_k_store_hopper.cuh"
#include "tasks/hopper/v41_index_q_prep_hopper.cuh"
#include "tasks/hopper/v41_inverse_rope_hopper.cuh"
#include "tasks/hopper/v41_kv_compress_hopper.cuh"
#include "tasks/hopper/v41_kv_gather_hopper.cuh"
#include "tasks/hopper/v41_kv_store_gather_hopper.cuh"
#include "tasks/hopper/v41_packed_linear_hopper.cuh"
#include "tasks/hopper/v41_linear_bf16_hopper.cuh"
#include "tasks/hopper/v41_linear_packed_norm_hopper.cuh"
#include "tasks/hopper/v41_argmax_slots_hopper.cuh"
#include "tasks/hopper/v41_engram_hopper.cuh"
#include "tasks/hopper/v41_dspark_hopper.cuh"
#include "tasks/hopper/v41_hc_hopper.cuh"
#include "tasks/hopper/v41_router_topk_hopper.cuh"
#include "tasks/hopper/v41_sparse_mla_hopper.cuh"
#include "tasks/hopper/v41_swa_kv_store_hopper.cuh"
// Speculative decoding: arch-neutral SIMT bodies. 63af900 includes them for blackwell only, so an sm_90a graph with
// mtp_verify_strict / mtp_accept_commit / mtp_prepare_verify / mtp_*_scatter tasks did not compile. Unguarded, as there.
#include "tasks/speculative_decoding/mtp_token_ops.cuh"
#include "tasks/speculative_decoding/target_verify_mtp.cuh"
// copy_layer_kernel (TASK_COPY), likewise blackwell-only in 63af900: W4A8_DIAG_LOCAL_ALLREDUCE registers each allreduce
// as a local copy (superinfer/mpk/adapters/mirage/diagnostic.py)
#include "tasks/speculative_decoding/eagle3_ops.cuh"
// Blackwell task impls

#include "tasks/blackwell/argmax_sm100.cuh"
#include "tasks/blackwell/attention_sm100.cuh"
// arch-agnostic scalar kernel (GLM-4.x router), shared with the sm100 build
#include "tasks/blackwell/glm_moe_router_sm100.cuh"
#include "tasks/blackwell/mul_sum_add_sm100.cuh"
#include "tasks/blackwell/topk_softmax_sm100.cuh"