# Record 8 (CLAIMS.md §8): run 39, 1×H200 (GPU 0 of a 2×H200 node in Canada), 2026-11-02

- **Pack:** `attn-rec8.tar`, sha256 `10aa8a8ce16e5edfe77f13cf7e85d77805fec1d4ae15909dbc2d9ac1fc7fa6e8`. Source `249acc772`.
- **Pull:** `PULL_SHA256SUMS` verified.
- **Try 1** failed in the dry-run build: `back_half.cu` included `<ATen/cuda/CUDAContext.h>`, which needs `cusparse.h`, and the image lacks it (`try1-build-error.txt`).
    - The coordinator installed `libcusparse-dev-13-0` and `libcusolver-dev-13-0` on the node (headers only), and try 2 ran.
    - The include was later replaced with c10-only code on the branch (`11e0a63ce`; kernel SASS unchanged).
- **Files:**
    - `main.log`: harness output, with every MEASURED row, F1–F4 and the verdict;
    - `raw/result.json`: per-block event medians (`layer_us`) and per-block CUPTI span medians (`spans`);
    - `build.log`, `node_check.log` (ALIGN-NODE PASS), `slice.log`;
    - `sass-check.txt`: local SM90 SASS and resources per arm.
