#!/usr/bin/env bash
# node: unpack tree A (5464518), make the disk row overridable (the snapshot shares the 700 GB disk), bootstrap four
set -x
cd /workspace && mkdir -p superinfer && tar -xzf src-5464518.tar.gz -C superinfer && cd superinfer || exit 1
sed -i 's/^  four) CARDS=4 DISK_GB=540 ;;/  four) CARDS=4 DISK_GB=${DISK_GB:-540} ;;/' scripts/preflight-node.sh
grep -n 'four) CARDS' scripts/preflight-node.sh
source /workspace/node-env-four.sh
exec bash scripts/node-bootstrap.sh --stage four
