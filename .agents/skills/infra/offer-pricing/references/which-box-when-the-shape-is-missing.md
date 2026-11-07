# When the exact card is not listed, and how to size against the credit

## When the single card does not exist

2xH200 at **$9.19/h** is the smallest bundle measured that day, against 8x at $42.94/h ← MEASURED
H100 SXM at ~**$2.13/h** carries `compute_cap 900`, the same SM90 target → right box to prove a code path ← MEASURED
H100 HBM3 ~3.35 TB/s against H200 ~4.8 TB/s ← EXTERNAL(vendor spec) → tok/s from an H100 boot is not an H200 number
H200 NVL (143 GB, sm90) has served as the H200 stand-in when no SXM is listed ← MEASURED, consequences in infra/fabric-topology
cards named sm120 answer an H200-shaped search → an SM90 kernel dies after the boot is paid for ← MEASURED

## Sizing against the credit

read `vastai show user --raw` before renting → `credit` is spendable, `balance` prints 0 on a funded team account ← MEASURED(`"balance": 0, "credit": 54.4`)
8xH200 at $45–49/h exhausts $82 in ~**1.7 h** ← MODEL(rate x credit) → the instruction carries a hard minute cap and the words "destroy at the cap whatever is still running"
~$15 credit rules out 4xH200 ($17–21/h, $46–56 per past run) ← MEASURED(2026-11-07)
you cannot fund a rental, only spend a balance that exists → name the provider, the top-up command, and whose card it charges
