#!/bin/bash
# Rehearse every step of docs/boot-plan.md without a GPU.
# Runs each step, checks the shape of its output, prints one line per step, exits non-zero
# at the first step that cannot run. Target: under 180 seconds.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
CKPT=tests/server/models/checkpoints/deepseek_v4_1
OUT=$(mktemp -d)
PORT=30111
FAILED=0
T0=$(date +%s)

step() {  # step <name> <cap-seconds> <expect-regex> <command...>
  local name="$1" cap="$2" pat="$3"; shift 3
  local s=$(date +%s) rc
  timeout "$cap" "$@" > "$OUT/$name.out" 2>&1
  rc=$?
  local el=$(( $(date +%s) - s ))
  if [ "$rc" -ne 0 ]; then
    printf 'STEP %-12s exit=%-3s %3ss FAIL (exit)\n' "$name" "$rc" "$el"; tail -3 "$OUT/$name.out" | sed 's/^/    /'
    FAILED=1; return 1
  fi
  if ! grep -qE "$pat" "$OUT/$name.out"; then
    printf 'STEP %-12s exit=%-3s %3ss FAIL (output)\n' "$name" "$rc" "$el"; tail -3 "$OUT/$name.out" | sed 's/^/    /'
    FAILED=1; return 1
  fi
  printf 'STEP %-12s exit=%-3s %3ss PASS\n' "$name" "$rc" "$el"
  return 0
}

echo "rehearsal in $OUT, no GPU, no network"
step s0-check   60 'LOCAL-CHECK: PASS'            bash scripts/boot-check.sh
step s0-probe   60 'role'                          $PY -m superinfer.kernels.probe --platform sm90 --json
step m1         60 '^M1:'                          $PY -m superinfer.bench kernels m1 --model $CKPT --device cpu --out $OUT/m1.jsonl
step m2         60 '^M2:'                          $PY -m superinfer.bench kernels m2 --model $CKPT --device cpu --out $OUT/m2.jsonl
step m3         60 '^M3:'                          $PY -m superinfer.bench kernels m3 --model $CKPT --device cpu --out $OUT/m3.jsonl
step m7         60 '^M7:'                          $PY -m superinfer.bench kernels m7 --model $CKPT --device cpu --out $OUT/m7.jsonl

# S3: start the stub engine, hit the routes, measure, stop. This proves the serving commands and
# the four-metric harness are wired; the numbers themselves are synthetic.
$PY -m superinfer.server --engine stub --port $PORT > "$OUT/s3-server.log" 2>&1 &
SRV=$!
ok=0
for _ in $(seq 1 30); do
  if curl -sf --noproxy '*' "http://127.0.0.1:$PORT/health" > "$OUT/s3-health.json" 2>/dev/null; then ok=1; break; fi
  sleep 1
done
s=$(date +%s)
if [ "$ok" = "1" ]; then
  rc=0
  $PY scripts/blackbox.py --url "http://127.0.0.1:$PORT" --timeout 60 > "$OUT/s3-blackbox.txt" 2>&1 || rc=$?
  [ "$rc" = "0" ] && printf 'STEP %-12s exit=%-3s %3ss PASS\n' "s3-routes" "0" "$(( $(date +%s) - s ))" || { printf 'STEP %-12s exit=%-3s %3ss FAIL\n' "s3-routes" "$rc" "$(( $(date +%s) - s ))"; FAILED=1; }
  s=$(date +%s)
  $PY -m superinfer.bench serve --url "http://127.0.0.1:$PORT" --runs 2 --warmup 1 --out "$OUT/s3-bench.jsonl" > "$OUT/s3-bench.txt" 2>&1
  VERDICT=$?
  if [ "$VERDICT" -le 2 ] && grep -qE 'itl|tok_s|accepted' "$OUT/s3-bench.txt"; then
    printf 'STEP %-12s exit=%-3s %3ss PASS\n' "s3-bench" "$VERDICT" "$(( $(date +%s) - s ))"
  else
    printf 'STEP %-12s exit=%-3s %3ss FAIL\n' "s3-bench" "$VERDICT" "$(( $(date +%s) - s ))"; tail -3 "$OUT/s3-bench.txt" | sed 's/^/    /'; FAILED=1
  fi
else
  printf 'STEP %-12s exit=%-3s %3ss FAIL (no /health in 30s)\n' "s3-server" "1" "30"
  tail -3 "$OUT/s3-server.log" | sed 's/^/    /'; FAILED=1
fi
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null

printf 'TOTAL %ss\n' "$(( $(date +%s) - T0 ))"
[ "$FAILED" = "0" ] && echo "REHEARSAL: PASS" || echo "REHEARSAL: FAIL"
exit "$FAILED"
