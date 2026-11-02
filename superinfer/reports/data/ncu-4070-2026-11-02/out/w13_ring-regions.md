| Region | Instructions | Stall samples | Top reasons (share of the region's samples) |
| --- | ---: | ---: | --- |
| stream: tile_group (dequant + HMMA) | 66.9% | 45.6% | short_sb 25%, long_sb 23%, mio 18%, math 13%, selected 11% |
| prologue: union, x staging, ring prefill | 14.9% | 33.4% | mio 44%, long_sb 38%, barrier 4%, selected 3% |
| stream: smem fragment + scale loads | 11.7% | 17.0% | short_sb 82%, mio 9%, selected 7% |
| stream: partial store + reset | 3.5% | 2.8% | long_sb 26%, wait 25%, lg 15%, selected 13%, mio 11% |
| stream: cp.async wait (load latency) | 2.5% | 0.8% | branch_resolving 40%, wait 24%, selected 19%, long_sb 10%, not_selected 4% |
| exit / stamps | 0.0% | 0.2% | wait 75%, selected 25% |
| stream: cp.async issue | 0.5% | 0.1% | no_inst 45%, selected 45%, not_selected 9% |

1536 instructions, 0 without a line chain; 18674 stall samples.

Top 15 stalled instructions:

| Offset | Region | Line (innermost) | SASS | Share | Reasons |
| --- | --- | --- | --- | ---: | --- |
| 0x5690 | stream: smem fragment + scale loads | mxfp4_tile.cuh:63 | `IMAD.SHL.U32 R40, R46, 0x800000, RZ` | 13.9% | short_sb 100%, selected 0% |
| 0x51f0 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:46 | `SHF.R.U32.HI R46, RZ, 0x3, R20` | 7.4% | short_sb 96%, no_inst 2% |
| 0x4cd0 | prologue: union, x staging, ring prefill | stream.cu:281 | `@P0   LEA R10, P1, R74, R10, 0x3` | 6.8% | long_sb 99%, selected 1% |
| 0x4c40 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:104 | `LOP3.LUT R23, R71, 0x7fffff, RZ, 0xc0, !PT` | 6.6% | long_sb 98%, selected 1% |
| 0x4b10 | prologue: union, x staging, ring prefill | stream.cu:269 | `SEL R14, RZ, 0x10, P0` | 4.5% | long_sb 92%, wait 4% |
| 0x4d40 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:45 | `IMAD.SHL.U32 R28, R24, 0x2, RZ` | 4.5% | short_sb 97%, not_selected 2% |
| 0x4c30 | prologue: union, x staging, ring prefill | stream.cu:145 | `LDGSTS.E.64 [R31+0x400][R10.64], P1` | 4.3% | mio 95%, lg 3% |
| 0x4d30 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:104 | `LDS.64 R44, [R44.X16+0x218]` | 4.3% | mio 95%, wait 4% |
| 0x4c60 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:104 | `LOP3.LUT R20, R33, 0xfffffffe, R14, 0xe2, !PT` | 4.3% | long_sb 98%, selected 1% |
| 0x4bc0 | prologue: union, x staging, ring prefill | stream.cu:139 | `LDGSTS.E.BYPASS.128 [R23][R8.64], !P0` | 3.8% | mio 97%, lg 2% |
| 0x4d00 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:104 | `LDS.64 R40, [R40.X16+0x210]` | 1.7% | mio 96%, selected 3% |
| 0x4be0 | prologue: union, x staging, ring prefill | stream.cu:139 | `LDGSTS.E.BYPASS.128 [R29+0x200][R20.64], !P0` | 1.7% | mio 90%, wait 4% |
| 0x53d0 | stream: smem fragment + scale loads | stream.cu:309 | `LDS.64 R46, [R46+0x400]` | 1.6% | mio 96%, selected 4% |
| 0x4c50 | stream: tile_group (dequant + HMMA) | stream.cu:310 | `LDS.128 R24, [R22]` | 1.6% | mio 90%, wait 6% |
| 0x4ba0 | prologue: union, x staging, ring prefill | stream.cu:139 | `@!PT  LDS RZ, [RZ]` | 1.5% | mio 97%, selected 2% |
