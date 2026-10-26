# STATUS — MPK V4.1 gates

Measured on \`lead3\` at \`bfa5d11\` (merge of w4a8 \`4f2d7d4\` on top of the relaunch fix \`80f89b3\`), 2026-10-26 14:35-14:46 CST.
Every number came from the command in the threshold column, run in the \`superinfer-wt/LEAD3\` checkout.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | full plan \`901\` ops, \`901\` wired, \`plan_gaps\` {}\` | every plan op mapped or named | PASS | bfa5d11 | 14:44 |
| G2 launch path | \`0\` | \`grep -c NotImplementedError superinfer/mpk/builders/bind.py\` = 0 | PASS | bfa5d11 | 14:37 |
| G3 wall | \`0\` hits outside \`adapters/mirage/\` | hits only under \`adapters/mirage/\` | PASS | bfa5d11 | 14:37 |
| G4 two real adapters | \`fake 0\` on tracked \`.py\`; portable \`92 passed, 248 deselected\` in 82.80 s; full \`243 passed, 97 skipped, 0 failed\` in 204.15 s | fake count 0 and portable green | PASS | bfa5d11 | 14:44 |
| G5 build env | exit \`1\`, 4 REFUSED (CUDA 13.4 \`dim3\`, gcc 16 \`target_compile_features\`, no python 3.12 at /workspace/v312, no \`libz3.so\`) | refuses on the measured mismatch | PASS | bfa5d11 | 14:41 |
| G6 CPU path | \`tests/mpk/test_serve_path.py\` \`2 passed\` in 5.01 s; smoke dry run prints a full REPORT with ids and a verdict line | one HTTP request returns real prompt-dependent ids and writes a run log | PASS | bfa5d11 | 14:45 |
| G7 device smoke | pre-rental half: \`scripts/smoke-w4a8.sh --dry-run\` \`DRY-RUN PASS\` exit \`0\`, ttft 498.965 ms, itl p50 31.159 / p95 33.612 ms, ids \`[1491, 2516, 4737, 8004, 24938, 19968, 31464, 23220]\`, deterministic. Device half: the first H200 run climbed 128 to 133.9 GB and OOM\u2019d on the 6th launch | tokens return and the peak stays inside 0.85 x 141 GB | PRE-RENTAL PASS, DEVICE FAIL on memory | bfa5d11 | 14:45 |
| G8 measured run | device run refused on memory, not on wiring. \`scripts/run-v41-mpk.sh --dry-run\` exit \`0\`, \`VERDICT: pending device\` | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: the weights are held twice | bfa5d11 | 14:46 |

## Notes that change a decision

- G8 is blocked by memory, not by the card. The protocol needs about 63 GB of a 141 GB H200. The run used 128 GB because loading keeps a per-tensor copy alive after \`torch.cat\` (about +62 GB), and re-ran \`init_func\` on every launch (about +1 GB x 103 launches).
- The relaunch defect is fixed at \`80f89b3\`: \`wire.WiredKernel._reinit\` is removed, the launch calls \`init_request_func\`. Device bytes stayed flat at 1043005440 across launches 1, 2, 3 on the local SM89 card.
- The double-hold defect is open. w4a8 was told at 14:44 to load straight into the single packed buffer; target peak 66 GB at 2048 + 256.
- Two commits waited 20+ minutes for a yes, not for work: \`4f2d7d4\` is now merged, the fix request is now sent.
- \`main\` moved to \`bd2e506\` at 13:09, which is 1 h 39 min after the 06:30 close of the merge window. \`origin/main\` and \`amd/main\` carry the same commit. This cycle merged nothing into \`main\`; \`lead3\` carries \`bfa5d11\` and merges at 05:00.
- The G4 command is \`.py\`-scoped. The working tree has 225 untracked \`fake\` hits under \`adapters/mirage/runtime/deps/cutlass/\`, which is gitignored vendor code, and 4 tracked \`.cuh\` hits under \`adapters/mirage/runtime/tasks/blackwell/\`, which are upstream Mirage kernel variable names (\`tCgC_fake\`). Our own Python holds 0.
- \`ckl\` (RTX 4070 Ti SUPER, CUDA 13.4 / gcc 16) gives an environment verdict only: G5 refuses there with exit \`1\`.
- Desktop disk is at 96 percent (21 GB free on /home). A fresh native build needs a few GB; clear \`lab/runs\` before the next build.
- GPU spend: the first H200 run has no \`lab/runs/ledger.jsonl\` entry. The ledger\u2019s newest row is the 05:33 dry run at 0 GPU-minutes. Record the rental before the next run.
