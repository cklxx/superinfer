#!/bin/bash
# stacksafe.sh (run 54): serve the stack with SUPERINFER_B_AR_EARLY_RELEASE=0 (fold rowl regrid tg), no nsys; gsm8k c8, gsm8k T0.6, longctx gates like phase5
S=/workspace/out/gemm/laneA/stack; D=/workspace/out/gemm3m/stacksafe; G=$D/gates; mkdir -p $G; cd $D
log() { echo "$(date -u +%T) $*"; }
CMD=$(sed 's#^.*\(/workspace/gemm-venv-b/bin/python \)#\1#' $S/cmd.txt); echo "$CMD" > $D/cmd.txt
( source $S/env-full.sh; export SUPERINFER_B_AR_EARLY_RELEASE=0; export -p > $D/env-full.sh; cd $D; eval "setsid nohup $CMD > $D/serve.log 2>&1 < /dev/null &"; echo $! > $D/spid )
log "serve"; t0=$(date +%s)
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 5; kill -0 $(cat $D/spid) 2>/dev/null || { log "server died"; exit 1; }; [ $(( $(date +%s) - t0 )) -gt 900 ] && { log "not ready in 900 s"; exit 1; }; done
log "ready after $(( $(date +%s) - t0 )) s; early-release lines: $(grep -ac 'consumer releases early' $D/serve.log); fold lines: $(grep -ac 'wq_b folds' $D/serve.log); tg lines: $(grep -ac 'temperature-only requests' $D/serve.log); moe43: $(grep -ac 'low-batch MoE on 43 of 43' $D/serve.log)"
cd /workspace/gemm-tools
TMPDIR=$G timeout 1200 python3 -I superinfer/bench/q1_gsm8k.py run --url http://127.0.0.1:8000 --eval tests/evals/gsm8k/gsm8k_eval.py --label stacksafe --output $G/gsm8k-stacksafe.json --max-concurrency 8 > $G/gsm8k-stacksafe.log 2>&1; log "gsm8k c8 rc=$? $(tail -1 $G/gsm8k-stacksafe.log | cut -c1-200)"
TMPDIR=$G timeout 1200 python3 -I /root/ab5/extra/q1_gsm8k_t.py run --url http://127.0.0.1:8000 --eval tests/evals/gsm8k/gsm8k_eval.py --label stacksafe-t06 --output $G/gsm8k-stacksafe-t06.json --temperature 0.6 --max-concurrency 8 > $G/gsm8k-stacksafe-t06.log 2>&1; log "gsm8k T0.6 rc=$? $(tail -1 $G/gsm8k-stacksafe-t06.log | cut -c1-200)"
TMPDIR=$G timeout 1200 python3 -I superinfer/bench/longctx_gate.py run --url http://127.0.0.1:8000 --eval tests/evals/gsm8k/gsm8k_eval.py --label stacksafe --output $G/longctx-stacksafe.json --model deepseek-ai/DeepSeek-V4.1-Flash > $G/longctx-stacksafe.log 2>&1; log "longctx rc=$? $(tail -1 $G/longctx-stacksafe.log | cut -c1-260)"
kill -TERM -- -$(cat $D/spid); sleep 15; kill -KILL -- -$(cat $D/spid) 2>/dev/null; log "STACKSAFE DONE"
