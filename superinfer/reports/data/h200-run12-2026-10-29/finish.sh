#!/usr/bin/env bash
# finish.sh: after q1x lands, pull ixe + q1x small outputs, then destroy mpk-batch12 (label-checked)
export TMPDIR=/data/tmp
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=30 -o LogLevel=ERROR"
H="-p 20409 root@163.75.93.53"; ID=58261704; cd /data/tmp/run12/pull
until ssh $O $H "grep -qE '^[0-9:]+ (BATCH5 DONE|q1r:|q1r SKIPPED)' /workspace/batch.log" 2>/dev/null; do sleep 30; done
echo "$(date +%T) q1r landed"
for i in 1 2 3; do
  ssh $O $H "cd /workspace && tar czf - --exclude=tmp --exclude=*.sqlite --exclude=*.nsys-rep out/ixe/benchmark.log out/ixe/spec.txt out/ixe/maps.txt out/ixe/node_check.log out/ixe/aiperf_artifacts/profile_export_aiperf.json out/ixe/aiperf_artifacts/profile_export.jsonl out/q1x out/q1r out/rge/benchmark.log out/rge/spec.txt out/rge/maps.txt out/rge/dock-lines.txt out/rge/aiperf_artifacts/profile_export_aiperf.json out/rge/aiperf_artifacts/profile_export.jsonl batch.log" > p15.tgz && tar tzf p15.tgz > /dev/null && break; sleep 10; done
tar xzf p15.tgz && echo "$(date +%T) pulled: $(ls out/ixe out/q1x/r 2>/dev/null | tr '\n' ' ')"
ssh $O $H "cd /workspace && grep -aE 'Lamport all-reduce fused|Traceback' out/ixe/serve.log | head -3" > out/ixe/serve-grep.txt 2>/dev/null
lab=$(vastai show instances --raw 2>/dev/null | python3 -c "import json,sys;print(next((i.get('label') or '' for i in json.loads(sys.stdin.read(),strict=False) if i['id']==$ID),''))")
[[ "$lab" == mpk-* ]] || { echo "label '$lab' not mpk-*: not destroying"; exit 1; }
for i in 1 2 3 4 5; do vastai destroy instance $ID -y && break; sleep 10; done
echo "$(date +%T) destroyed $ID"
kill $(cat /data/tmp/run12/safety.pid) 2>/dev/null
sleep 10; vastai show instances --raw 2>/dev/null | python3 -c "import json,sys;print([ (i['id'],i.get('label'),i['actual_status']) for i in json.loads(sys.stdin.read(),strict=False)])"
