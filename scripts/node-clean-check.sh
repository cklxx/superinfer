#!/usr/bin/env bash
# Prove a GPU node is clean before it is released: no superinfer/deepinfer process, no GPU compute
# process, GPU memory back to idle, no leftover shared memory, no credentials or weights left behind.
# Prints one PASS/FAIL line per check, then NODE: CLEAN or NODE: DIRTY. Exit 0 only when CLEAN.
#
#   MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017 scripts/node-clean-check.sh
#
# MODEL_DIR (optional): weights that must be gone when the node is released.
# GPU_IDLE_MIB (default 1024): per-GPU memory.used ceiling that counts as idle.
set -u
GPU_IDLE_MIB="${GPU_IDLE_MIB:-1024}"
failed=0

check() {  # check <name> <0|1> <detail>
    if [ "$2" -eq 0 ]; then echo "PASS $1: $3"; else echo "FAIL $1: $3"; failed=$((failed + 1)); fi
}

procs=$(pgrep -af 'superinfer\.server|superinfer\.bench|offline_inference\.py|deepinfer' | grep -v -e pgrep -e node-clean-check || true)
check processes "$([ -z "$procs" ] && echo 0 || echo 1)" "${procs:-none running}"

if command -v nvidia-smi >/dev/null 2>&1; then
    apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)
    check gpu-apps "$([ -z "$apps" ] && echo 0 || echo 1)" "${apps:-no compute processes}"
    busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
        awk -F', ' -v max="$GPU_IDLE_MIB" '$2 > max {printf "gpu%s=%sMiB ", $1, $2}')
    check gpu-memory "$([ -z "$busy" ] && echo 0 || echo 1)" "${busy:-every GPU <= ${GPU_IDLE_MIB} MiB}"
else
    check gpu-apps 1 "nvidia-smi not found"
fi

shm=$(find /dev/shm -maxdepth 1 -user "$(id -u)" \( -name 'superinfer*' -o -name 'deepinfer*' -o -name 'nccl*' -o -name 'torch_*' \) 2>/dev/null)
check shared-memory "$([ -z "$shm" ] && echo 0 || echo 1)" "${shm:-no superinfer/deepinfer/nccl/torch segments in /dev/shm}"

creds=""
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && creds="$creds $f"; done
check credentials "$([ -z "$creds" ] && echo 0 || echo 1)" "${creds:-no Hugging Face token on disk}"

if [ -n "${MODEL_DIR:-}" ]; then
    check weights "$([ -e "$MODEL_DIR" ] && echo 1 || echo 0)" "$MODEL_DIR $([ -e "$MODEL_DIR" ] && echo still present || echo removed)"
fi

if [ "$failed" -eq 0 ]; then echo "NODE: CLEAN"; exit 0; fi
echo "NODE: DIRTY — $failed check(s) failed"
exit 1
