CAP=1793300336
until grep -q 'BATCH DONE' /workspace/batch.log; do sleep 15; done
lft() { echo $(( CAP - $(date +%s) )); }
if [ $(lft) -ge 840 ]; then
  ( export TMPDIR=/workspace/tmp CUDA_VISIBLE_DEVICES=0; rm -rf /workspace/s1c; mkdir -p /workspace/s1c /workspace/out/s1c
    rm -rf /usr/local/lib/python3.12/dist-packages/vllm && cp -a /workspace/vllm-orig /usr/local/lib/python3.12/dist-packages/vllm
    tar xzf /root/b12/s1c.tgz -C /workspace/s1c && cd /workspace/s1c
    timeout --kill-after=20s $(( $(lft) - 90 )) bash superinfer/spec_graph/h200_dummy.sh /workspace/out/s1c/s1a > /workspace/out/s1c/s1a.log 2>&1
    echo "$(date +%T) s1c s1a rc=$? $(grep -aE 'STATE:|MUTANT|PREP-PASS|DONE' /workspace/out/s1c/s1a.log | tr '\n' ';' | cut -c1-500)" ) &
fi
if [ $(lft) -ge 420 ]; then bash /root/b12/j16.sh; else echo "$(date +%T) j16 SKIPPED: $(( $(lft) / 60 )) min to destroy"; fi
wait
echo "$(date +%T) POST DONE"
