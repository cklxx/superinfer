#!/usr/bin/env bash
# Reproduce on a local sm_89 GPU (4070 Ti SUPER): sources, two NCU reports, tables.
# Check `nvidia-smi --query-compute-apps=pid,process_name --format=csv` first.
set -euo pipefail
export TMPDIR=/data/tmp
H=$(cd "$(dirname "$0")" && pwd)
W=${NCU_WORK:-/data/tmp/si-gemm-ncu}
PY=${NCU_PY:-/data/tmp/si-gemm-run/imgpy}
mkdir -p "$W/src" "$W/rep" "$W/cubin"
for f in pipeline.cu pipeline.py check_pipeline.py expert_union.cuh mxfp4_tile.cuh; do
  git -C "$H" show "ba7fb290f:superinfer/kernels/moe_gemm/$f" > "$W/src/$f"  # run 37's source
done
export TORCH_EXTENSIONS_DIR="$W/ext" SI_MOE_STAGES=5 SI_MOE_STAGES2=5 MAX_JOBS=2
ncu --set full --import-source yes --target-processes all --kernel-name regex:moe_pipeline \
  --launch-skip 3 --launch-count 1 -f -o "$W/rep/pipeline" "$PY" "$H/ncu_driver.py" --which pipeline --src "$W/src"
ncu --set full --import-source yes --target-processes all --kernel-name 'regex:w13_ring|w13_act|w2_ring|w2_sum' \
  --launch-skip 12 --launch-count 4 -f -o "$W/rep/ring" "$PY" "$H/ncu_driver.py" --which ring --src "$W/src"
(cd "$W/cubin" && rm -f ./*.cubin \
  && cuobjdump -xelf all "$W/ext/ncu_moe_pipeline_r1/ncu_moe_pipeline_r1.so" \
  && cuobjdump -xelf all "$W/ext/ncu_moe_stream_5_5_2/ncu_moe_stream_5_5_2.so") > /dev/null
"$PY" "$H/ncu_summary.py" "$W/rep/pipeline.ncu-repz" "$W/rep/ring.ncu-repz" > "$H/out/kernels.md"
ncu --import "$W/rep/pipeline.ncu-repz" --page source --csv --print-source sass > "$W/rep/pipeline-sass.csv"
"$PY" "$H/ncu_attrib.py" "$W/rep/pipeline-sass.csv" "$W/cubin/pipeline.sm_89.cubin" \
  _ZN10superinfer8moe_gemm4pipe12moe_pipelineIiLi0ELi1ELb0EEEvNS1_6ParamsE "$H/regions-pipeline.json" > "$H/out/pipeline-regions.md"
for k in w13_ring w2_ring; do
  ncu --import "$W/rep/ring.ncu-repz" --kernel-name "regex:$k" --page source --csv --print-source sass > "$W/rep/$k-sass.csv"
  fn=$(nvdisasm -c "$W/cubin/stream.sm_89.cubin" | grep -o "\.text\._ZN[^ ]*${k}IiLi5EEEv[^ ]*" | head -1 | sed 's/^\.text\.//')
  "$PY" "$H/ncu_attrib.py" "$W/rep/$k-sass.csv" "$W/cubin/stream.sm_89.cubin" "$fn" "$H/regions-$k.json" > "$H/out/$k-regions.md"
done
for k in pipeline w13_ring w2_ring; do
  "$PY" "$H/loops_csv.py" "$W/rep/$k-sass.csv" > "$H/out/$k-loops.txt"
  "$PY" "$H/conflicts.py" "$W/rep/$k-sass.csv" > "$H/out/$k-conflicts.txt"
done
