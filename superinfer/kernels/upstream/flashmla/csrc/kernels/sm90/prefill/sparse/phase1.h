// Copied from deepseek-ai/FlashMLA@ba89a3466e9470ad08ab39738d4e7bb66989e1e7 (MIT) and adapted; see NOTICE
#pragma once

#include "kernels/params.h"

namespace sm90::prefill::sparse_fwd {

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_kernel(const SparseAttnFwdParams& params);

}
