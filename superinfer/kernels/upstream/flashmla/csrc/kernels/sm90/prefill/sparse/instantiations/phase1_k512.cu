// Copied from deepseek-ai/FlashMLA@ba89a3466e9470ad08ab39738d4e7bb66989e1e7 (MIT) and adapted; see NOTICE
#include "../phase1.h"
#include "../phase1.cuh"

namespace sm90::prefill::sparse_fwd {

// NOTE (intlsy): We instantiate run_fwd_phase1_kernel in two .cu files as functions with HAVE_TOPK_LENGTH
// = true / false respectively, to compile them in parallel.
template void run_fwd_phase1_kernel<512, false>(const SparseAttnFwdParams& params);

}
