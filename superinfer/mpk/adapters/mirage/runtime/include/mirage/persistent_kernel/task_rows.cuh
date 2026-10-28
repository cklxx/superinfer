// SuperInfer: a task-local row pointer, without copying or changing RuntimeConfig.
#pragma once

__device__ __forceinline__ int *mpk_task_qo_indptr(
    unsigned int pos, unsigned int const *draft_bits, int *draft_rows, int *target_rows) {
  bool const draft = (__ldg(&draft_bits[pos >> 5]) >> (pos & 31)) & 1u;
  return draft ? draft_rows : target_rows;
}
