| Region | Instructions | Stall samples | Top reasons (share of the region's samples) |
| --- | ---: | ---: | --- |
| consumer epilogue: warp reduction + partial stores | 9.0% | 36.0% | barrier 44%, mio 12%, wait 12%, short_sb 11%, long_sb 6% |
| producer (warp 0) | 2.0% | 20.5% | sleep 57%, branch_resolving 11%, wait 8%, mio 7%, lg 7% |
| consumer: W13 K-group loop | 12.9% | 10.9% | math 27%, wait 24%, selected 23%, short_sb 14%, not_selected 6% |
| act loader (warp 1) | 6.3% | 7.9% | branch_resolving 34%, wait 14%, short_sb 14%, mio 13%, lg 6% |
| consumer epilogue: fence + bar + counter atomic + mailbox | 0.3% | 6.1% | barrier 53%, membar 31%, long_sb 6%, wait 4% |
| consumer: claim wait + stamps | 51.2% | 4.2% | branch_resolving 36%, short_sb 30%, wait 15%, no_inst 7%, selected 6% |
| consumer epilogue: bar + acc to smem | 1.3% | 4.0% | mio 77%, wait 10%, selected 6% |
| consumer: W2 K-group loop | 4.5% | 3.4% | math 40%, selected 24%, short_sb 13%, wait 13%, not_selected 6% |
| finisher: mailbox poll | 12.1% | 3.2% | short_sb 59%, branch_resolving 11%, wait 7%, sleep 7%, mio 5% |
| kernel prologue / role split / exit | 0.0% | 3.1% | barrier 85%, imc 6% |
| finisher: act | 0.2% | 0.5% | long_sb 39%, lg 16%, wait 12%, mio 10%, selected 10% |
| finisher: top-k sum | 0.1% | 0.2% | long_sb 75%, wait 10%, selected 6%, branch_resolving 4% |
| x staging (warp 1) | 0.0% | 0.1% | long_sb 48%, membar 21%, wait 14%, no_inst 7%, imc 3% |
| unattributed | 0.0% | 0.0% | math 100% |

3272 instructions, 0 without a line chain; 50458 stall samples.

Top 15 stalled instructions:

| Offset | Region | Line (innermost) | SASS | Share | Reasons |
| --- | --- | --- | --- | ---: | --- |
| 0x3330 | consumer epilogue: warp reduction + partial stores | pipeline.cu:602 | `BSSY B0, 0x100052c7fa0` | 14.7% | barrier 100%, not_selected 0% |
| 0xcb50 | producer (warp 0) | sm_30_intrinsics.hpp:372 | `WARPSYNC R76` | 11.6% | sleep 100%, branch_resolving 0% |
| 0x8880 | act loader (warp 1) | pipeline.cu:166 | `LOP3.LUT P0, RZ, R7, 0x80000000, R6, 0x48, !PT` | 4.0% | branch_resolving 61%, short_sb 26% |
| 0x3ed0 | consumer epilogue: fence + bar + counter atomic + mailbox | pipeline.cu:530 | `BSSY B3, 0x100052c8d40` | 3.3% | barrier 99%, wait 1% |
| 0xaf20 | kernel prologue / role split / exit | pipeline.cu:808 | `@P0   EXIT` | 2.3% | barrier 100% |
| 0x16f0 | consumer: claim wait + stamps | pipeline.cu:166 | `LOP3.LUT P0, RZ, R12, 0x80000000, R11, 0x48, !PT` | 2.0% | branch_resolving 47%, short_sb 46% |
| 0x3540 | consumer epilogue: warp reduction + partial stores | pipeline.cu:603 | `SHF.R.S32.HI R22, RZ, 0x1f, R11` | 1.9% | long_sb 92%, branch_resolving 3% |
| 0x4e80 | finisher: mailbox poll | pipeline.cu:725 | `ISETP.GE.AND P0, PT, R4, R3, PT` | 1.4% | short_sb 84%, branch_resolving 13% |
| 0x9420 | producer (warp 0) | pipeline.cu:166 | `LOP3.LUT P0, RZ, R13, 0x80000000, R12, 0x48, !PT` | 1.3% | branch_resolving 80%, short_sb 8% |
| 0x3f40 | consumer epilogue: fence + bar + counter atomic + mailbox | pipeline.cu:616 | `BSSY B2, 0x100052c8cd0` | 1.3% | membar 100%, wait 0% |
| 0x3450 | consumer epilogue: warp reduction + partial stores | pipeline.cu:602 | `@P0   BRA 0x100052c7f90` | 1.2% | barrier 94%, wait 4% |
| 0x3bf0 | consumer epilogue: warp reduction + partial stores | pipeline.cu:606 | `FADD R26, R26, R25` | 1.1% | short_sb 98%, selected 2% |
| 0x3e60 | consumer epilogue: warp reduction + partial stores | pipeline.cu:609 | `STG.E [R22.64], R25` | 1.0% | lg 55%, mio 35% |
| 0x3c10 | consumer epilogue: warp reduction + partial stores | pipeline.cu:606 | `FADD R26, R26, R29` | 0.9% | short_sb 94%, wait 4% |
| 0x3be0 | consumer epilogue: warp reduction + partial stores | pipeline.cu:606 | `LDS R31, [R28+0x1800]` | 0.8% | mio 89%, wait 8% |
