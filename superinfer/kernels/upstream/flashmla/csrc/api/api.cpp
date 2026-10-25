// Copied from deepseek-ai/FlashMLA@ba89a3466e9470ad08ab39738d4e7bb66989e1e7 (MIT) and adapted; see NOTICE
#include <pybind11/pybind11.h>

// superinfer: only the SM90 sparse prefill is built; the other FlashMLA entry points are not copied.
void register_sparse_prefill(pybind11::module_& m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "FlashMLA SM90 sparse prefill (superinfer copy)";
    register_sparse_prefill(m);
}
