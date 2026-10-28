#!/usr/bin/env bash
# scripts/model/pic.sh GRAPHS [OUT]: the R1 vs R6 step MODEL (r6sim.py static, 128 workers) on GRAPHS/r1 and GRAPHS/r6
# (scripts/model/graphs.sh GRAPHS builds them), at F = 1..4, OUT/sim-<g>-f<F>.txt; prints the PATH / R6SIM lines.
# Every price below names its measurement on its own line (docs/core-standards.md C10); ASSUMED marks a factor with
# none on file. README.md lists the open ones and the last run's table.
#
# BASE PRICES (r6sim.py): tables/h200-run3-r1.tsv, run 3's H200 in-graph per-task medians (MEASURED: 4xH200 NVL,
#   fdebdb2, rank 0, R1, 95 iterations, prompt 64 + 32 tokens: a SHORT context, not C9's 2048). R > 1 adds
#   (p<R> - p<1>) x 1.333 from tables/sm89-cold-r<R>.tsv (MEASURED cold L2 on an sm_89 card; source per row).
#   Kinds run 3 did not time: p<R> x 1.333. The x1.333 (4070 -> H200 per task) is ASSUMED.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
G=${1:?usage: pic.sh GRAPHS [OUT]}
O=${2:-$G}
PY=${PY:-$ROOT/.venv/bin/python}
C=(
  # 0043 router_gate on v41_linear_bf16: 8d04874e, sm_89 cold (96 MB flush) 8 rows 2.8 us; x1.6 to H200 ASSUMED
  router_gate_router_logits=4.5
  # 0044's own norm task (476a5be4): no timing on file; run 3's pre-0044 attn_norm was 6.50 us (1 task); 3.5 ASSUMED
  attn_norm_x_norm=3.5 ffn_norm_x_norm=3.5
  # the final norm (v41_hc_norm, as the norm task above): the same ASSUMED 3.5 us
  final_norm_x_norm=3.5
  # run 3 attend_split 31.76 us x 89f1340f's 4070 cold ratio 20615/67976 cycles (16 heads, tile 64)
  attend_split_partial=9.63
  # run 3 merge+rope 6.02 us x 40e4a809 cold 9704/19053 cycles (SPLITS 10) x 9507591a T9 (a) cold 2.33/4.90 us
  attn_inverse_rope_attn_out=1.46
)
MARKOV=(
  # DSpark Markov kinds (R6 graph only; not in run 3's graph): head 6 and embed 2 ASSUMED (no timing on file);
  # argmax_partial 9.76 and token 1.82 = run 3's target argmax_partial and argmax_reduce medians (R1)
  'dspark_markov_head_dspark_markov_logits_#=6' dspark_markov_argmax_partial_value=9.76
  'dspark_markov_token_dspark_token_#=1.82' 'dspark_markov_embed_dspark_e_#=2' dspark_markov_embed_dspark_e=2
  # DSpark front and draft kinds (R6 graph only), none timed: MODEL proxies
  # main proj (v41_linear_packed, 40 rows x K 15360 fp8 a task, 818 KB of input views): run 3's o_proj in-graph
  # rate (86.5 KB in 8.80 us, R1) x its bytes
  dspark_main_proj_dspark_y=83.2
  # one-row hc_pre_apply: si-preflight hc_cold_sm89.txt hc_pre_apply R1 4.4 us wall - 3.5 launch = 0.9 (the table's
  # MODEL-derived hc row) x 1.333
  hc_pre_apply_x=1.2
  # rmsnorm of [R, 5120]: the ASSUMED 3.5 us norm task
  dspark_main_norm_dspark_z=3.5
  # the unfused SWA store (v41_swa_kv_store): swa_device_check --time 2026-10-28, sm_89 warm, R5 3653 cycles /
  # 2640 MHz = 1.38 us x 1.333
  'swa_kv_store_dspark_swa_l#=1.84' swa_kv_store_swa_block=1.84
)
R1=(
  # router_topk: run 3 7.65 us x sm_89 cycles 8561/11888 at R1 (3f39c89d 11888 -> 9847, then 678ce6bb 9852 -> 8561)
  router_topk_topk_weight=5.51
  # linear_packed BATCH 1, 3a456fc1, H200 cold MEASURED (one task): q_b 25.4 -> 15.5, o_proj 16.1 -> 13.4, q_a_kv
  # 16.0 -> 11.4, index_q 15.9 -> 11.0 us; applied as ratios to run 3's in-graph medians
  'q_b_proj_q=*0.610' 'o_proj_x_partial=*0.832' 'q_a_kv_proj_q_a_kv=*0.7125' 'index_q_proj_index_q_bf#=*0.692'
)
R6=(
  # router_topk R6: run 3 7.65 us x R5 cycles 10791 (3f39c89d) x 9439/10765 (678ce6bb) / R1 11888; R5 stands for R6
  router_topk_topk_weight=6.09
)
# --w13 22.3,1.66,1.0: run 3's experts_w13 p90 22.27 us (busy) and median 1.66 (idle), MEASURED under EP; frac 1.0 =
#   every task busy, the TP layout's. ASSUMED: a TP task costs an EP busy task.
# --ar 6.8,6,6: the oneshot AR tile's exec ~ run 3's attention AR tile exec median 6.64 us (rank 0, 91 iterations);
#   + 6 us skew per call ASSUMED (run 3's MoE AR exec median was 18.40 us under EP).
# --hop 0.96 (r6sim's default): the event hop; run 3's attention AR hop median was 1.07 us, min 0.74.
# F: a MoE speed-up (W13 and W2+combine per task / F), ASSUMED; F = 1 is today's kernels.
mkdir -p "$O"
sim() { local g=$1 F=$2; shift 2
  "$PY" "$ROOT/scripts/model/r6sim.py" "$G/$g/task_graph_rank0.json" --scale-mode add --w13 22.3,1.66,1.0 \
    --ar 6.8,6,6 --path --top 60 "$@" > "$O/sim-$g-f$F.txt" 2>&1; }
for F in 1 2 3 4; do
  w=$(python3 -c "print(round(1 / $F, 4))")
  sim r1 "$F" --rows 1 --draft-rows 1 --set "${C[@]}" "${R1[@]}" "experts_w#_expert_act=*$w" "moe_combine_x_partial=*$w" &
  sim r6 "$F" --rows 6 --draft-rows 5 --set "${C[@]}" "${MARKOV[@]}" "${R6[@]}" "experts_w#_expert_act=*$w" \
    "moe_combine_x_partial=*$w" &
  wait
done
for f in "$O"/sim-r1-f[1-4].txt "$O"/sim-r6-f[1-4].txt; do
  grep -q '^R6SIM .*work/' "$f" || { echo "PIC: FAIL $(basename "$f"): $(tail -n 1 "$f")"; exit 1; }
  echo "$(basename "$f" .txt): $(grep -a '^PATH' "$f" | cut -c1-40); $(grep -a '^R6SIM' "$f" | grep -o 'greedy.*')"
done
