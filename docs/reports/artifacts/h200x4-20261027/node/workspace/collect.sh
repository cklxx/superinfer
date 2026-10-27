#!/usr/bin/env bash
# node: gather every log and fact of the 4xH200 run into /workspace/collect-<name>.tar.gz; safe to rerun
set -u
S=${1:-final}
D=/workspace/collect/$S
rm -rf "$D"; mkdir -p "$D"/{workspace,build,runs,system,generated}
cd /workspace
cp -a bootstrap.log download.log node-preflight-rel.log bench-*.log setup-a.sh node-env-four.sh dl.py onstart.sh \
  a-to-b.patch.gz b-to-c.patch collect.sh "$D/workspace/" 2>/dev/null
cp -a superinfer/SOURCE_REVISION "$D/workspace/SOURCE_REVISION.tree-a" 2>/dev/null
cp -a superinfer-b/SOURCE_REVISION "$D/workspace/SOURCE_REVISION.tree-b" 2>/dev/null
cp -a /root/.cache/superinfer/mirage-native/*.log /workspace/tmp/rustup.log "$D/build/" 2>/dev/null
cp -a superinfer-b/lab/runs/. "$D/runs/" 2>/dev/null
[ -d superinfer/lab/runs ] && cp -a superinfer/lab/runs "$D/runs-tree-a" 2>/dev/null
# the one node-local edit to tree A (the disk row), against the packaged file
mkdir -p "$D/orig" && tar -xzf src-5464518.tar.gz -C "$D/orig" ./scripts/preflight-node.sh 2>/dev/null || tar -xzf src-5464518.tar.gz -C "$D/orig" scripts/preflight-node.sh
diff -u "$D/orig/scripts/preflight-node.sh" superinfer/scripts/preflight-node.sh > "$D/workspace/node-local-edit-preflight-node.diff"; rm -rf "$D/orig"
nvidia-smi > "$D/system/nvidia-smi.txt" 2>&1
nvidia-smi -q > "$D/system/nvidia-smi-q.txt" 2>&1
nvidia-smi topo -m > "$D/system/nvidia-smi-topo.txt" 2>&1
nvidia-smi nvlink -s > "$D/system/nvidia-smi-nvlink.txt" 2>&1
lscpu > "$D/system/lscpu.txt" 2>&1; free -b > "$D/system/free.txt"; df -B1 / > "$D/system/df.txt"
uname -a > "$D/system/uname.txt"; cat /etc/os-release > "$D/system/os-release.txt"
nvcc --version > "$D/system/nvcc.txt" 2>&1; mpirun --version > "$D/system/mpirun.txt" 2>&1
/workspace/superinfer/.venv/bin/python -c 'import importlib.metadata as m; print("\n".join(sorted(f"{d.metadata[\"Name\"]}=={d.version}" for d in m.distributions())))' > "$D/system/venv-packages.txt" 2>&1
env | grep -viE 'key|token|secret|pass|auth|cred' | sort > "$D/system/env-redacted.txt"
ps -eo pid,etime,pcpu,rss,args > "$D/system/ps.txt"
dmesg 2>/dev/null | tail -300 > "$D/system/dmesg-tail.txt"
find /tmp /workspace/tmp -maxdepth 4 \( -name '*.cu' -o -name '*.cuh' -o -name '*.log' -o -name '*.json' -o -name '*.txt' \) \
  -newer /workspace/dl.py -size -50M 2>/dev/null | grep -v '/collect/' | head -500 > "$D/system/generated-files.txt"
while read -r f; do cp --parents "$f" "$D/generated/" 2>/dev/null; done < "$D/system/generated-files.txt"
cp -a /workspace/hang-*.txt "$D/system/" 2>/dev/null; cp -a /workspace/runs-attempt1-c52787e "$D/runs-attempt1" 2>/dev/null; cp -a /workspace/launch-d.sh /workspace/c-to-d.patch /workspace/bench-d.log "$D/workspace/" 2>/dev/null
date -u +%FT%TZ > "$D/collected-at.txt"
cd /workspace/collect && tar -czf "/workspace/collect-$S.tar.gz" "$S" && md5sum "/workspace/collect-$S.tar.gz" && du -sh "$S" "/workspace/collect-$S.tar.gz" | tr '\n' ' '
