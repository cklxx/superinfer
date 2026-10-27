#!/usr/bin/env bash
# Node side, before the destroy: gather every log and fact of the run into $WS/collect-<name>.tar.gz. Safe to rerun.
# From the 4xH200 run of 2026-10-27 (/data/tmp/four-run/collect.sh), with the run-specific names taken out.
# The last line is `COLLECT <name>: <md5>  <tarball> <size>`. Pull the tarball, compare md5 on both sides, then destroy.
#
#   bash scripts/node-collect.sh [name]          # name [final]
#
# WS  the node's work disk [/workspace]; SRC the unpacked source [$WS/superinfer]
set -u
S=${1:-final}
WS=${WS:-/workspace}
SRC=${SRC:-$WS/superinfer}
D=$WS/collect/$S
rm -rf "$D"; mkdir -p "$D"/{workspace,build,runs,system,generated}
cd "$WS" || { echo "COLLECT $S: FAIL no $WS"; exit 1; }
# the top-level logs, notes and patches next to the source: node-run.out, download.log, *.patch, ...
find "$WS" -maxdepth 1 -type f \( -name '*.log' -o -name '*.out' -o -name '*.sh' -o -name '*.patch' -o -name '*.patch.gz' \
  -o -name '*.txt' -o -name '*.py' \) -size -50M -exec cp -a {} "$D/workspace/" \; 2>/dev/null
cp -a "$SRC/SOURCE_REVISION" "$D/workspace/" 2>/dev/null
cp -a "$HOME"/.cache/superinfer/mirage-native/*.log "$WS"/tmp/*.log "$D/build/" 2>/dev/null
# without the profiler's whole buffers (2 GB a rank): node-profile.sh packs rank 0's written part as raw-rank0.tar.*
[ -d "$SRC/lab/runs" ] && tar -C "$SRC/lab/runs" --exclude='profile_rank*.bin' -cf - . | tar -C "$D/runs" -xf - 2>/dev/null
# the reference runs (node-reference-check.sh: accept-*/accept.json and routes.json, L*-P*/reference.json, logs)
REF_RUNS=${REF_HOME:-$WS/ref-check}/runs
[ -d "$REF_RUNS" ] && mkdir -p "$D/ref-runs" && tar -C "$REF_RUNS" --exclude='*.safetensors' --exclude='*.bin' -cf - . \
  | tar -C "$D/ref-runs" -xf - 2>/dev/null
nvidia-smi > "$D/system/nvidia-smi.txt" 2>&1
nvidia-smi -q > "$D/system/nvidia-smi-q.txt" 2>&1
nvidia-smi topo -m > "$D/system/nvidia-smi-topo.txt" 2>&1
nvidia-smi nvlink -s > "$D/system/nvidia-smi-nvlink.txt" 2>&1
lscpu > "$D/system/lscpu.txt" 2>&1; free -b > "$D/system/free.txt"; df -B1 / "$WS" > "$D/system/df.txt" 2>&1
uname -a > "$D/system/uname.txt"; cat /etc/os-release > "$D/system/os-release.txt" 2>&1
nvcc --version > "$D/system/nvcc.txt" 2>&1; mpirun --version > "$D/system/mpirun.txt" 2>&1
"$SRC/.venv/bin/python" -c 'import importlib.metadata as m; print("\n".join(sorted(f"{d.metadata[\"Name\"]}=={d.version}" for d in m.distributions())))' > "$D/system/venv-packages.txt" 2>&1
env | grep -viE 'key|token|secret|pass|auth|cred' | sort > "$D/system/env-redacted.txt"
ps -eo pid,etime,pcpu,rss,args > "$D/system/ps.txt"
dmesg 2>/dev/null | tail -300 > "$D/system/dmesg-tail.txt"
# the kernel sources, logs and plans the run generated, newer than the unpacked source
mark=$WS/superinfer-source.tar.gz; [ -e "$mark" ] || mark=$SRC/SOURCE_REVISION
find /tmp "$WS/tmp" -maxdepth 4 \( -name '*.cu' -o -name '*.cuh' -o -name '*.log' -o -name '*.json' -o -name '*.txt' \) \
  -newer "$mark" -size -50M 2>/dev/null | grep -v '/collect/' | head -500 > "$D/system/generated-files.txt"
while read -r f; do cp --parents "$f" "$D/generated/" 2>/dev/null; done < "$D/system/generated-files.txt"
date -u +%FT%TZ > "$D/collected-at.txt"
cd "$WS/collect" && tar -czf "$WS/collect-$S.tar.gz" "$S" || { echo "COLLECT $S: FAIL tar"; exit 1; }
echo "COLLECT $S: $(md5sum "$WS/collect-$S.tar.gz") $(du -sh "$WS/collect-$S.tar.gz" | cut -f1)"
