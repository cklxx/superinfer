| Region | Instructions | Stall samples | Top reasons (share of the region's samples) |
| --- | ---: | ---: | --- |
| stream: tile_group (dequant + HMMA) | 61.1% | 41.0% | short_sb 44%, math 15%, selected 12%, mio 10%, long_sb 8% |
| prologue: union, h staging, ring prefill | 10.7% | 20.4% | long_sb 56%, mio 11%, barrier 6%, lg 5%, wait 5% |
| stream: cp.async issue | 7.7% | 19.1% | mio 81%, lg 8%, wait 5%, selected 4% |
| stream: cp.async wait (load latency) | 3.6% | 9.0% | long_sb 72%, wait 13%, branch_resolving 7% |
| stream: smem fragment + scale loads | 12.3% | 6.3% | mio 70%, selected 16%, wait 5%, not_selected 4% |
| stream: partial store + reset | 4.6% | 4.0% | lg 26%, long_sb 25%, mio 17%, wait 11%, selected 9% |
| exit / stamps | 0.0% | 0.3% | wait 83%, selected 12%, branch_resolving 4% |

1104 instructions, 0 without a line chain; 9276 stall samples.

Top 15 stalled instructions:

| Offset | Region | Line (innermost) | SASS | Share | Reasons |
| --- | --- | --- | --- | ---: | --- |
| 0x3260 | prologue: union, h staging, ring prefill | stream.cu:439 | `@P0   IADD3 R8, P2, R8, 0x200, RZ` | 10.9% | long_sb 99%, selected 0% |
| 0x3960 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:45 | `IMAD.SHL.U32 R81, R23, 0x10, RZ` | 8.7% | short_sb 100%, selected 0% |
| 0x32c0 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:46 | `SHF.R.U32.HI R32, RZ, 0x3, R24` | 8.0% | short_sb 99%, wait 1% |
| 0x3910 | stream: smem fragment + scale loads | stream.cu:488 | `LDS.64 R16, [R81+0x400]` | 4.5% | mio 98%, not_selected 1% |
| 0x31c0 | stream: cp.async issue | stream.cu:139 | `@!PT  LDS RZ, [RZ]` | 4.4% | mio 96%, selected 2% |
| 0x3250 | stream: tile_group (dequant + HMMA) | stream.cu:489 | `LDS.128 R16, [R28+0x500]` | 4.2% | long_sb 79%, mio 17% |
| 0x3100 | stream: cp.async wait (load latency) | stream.cu:155 | `BSYNC B0` | 4.1% | long_sb 94%, branch_resolving 3% |
| 0x31b0 | stream: cp.async issue | stream.cu:139 | `@!PT  LDS RZ, [RZ]` | 3.7% | mio 99%, selected 1% |
| 0x3200 | stream: cp.async issue | stream.cu:145 | `LDGSTS.E.64 [R33+0x400][R12.64], P1` | 3.1% | mio 75%, lg 14% |
| 0x30e0 | stream: cp.async wait (load latency) | stream.cu:155 | `BRA 0x100052cc900` | 2.6% | long_sb 97%, wait 2% |
| 0x3240 | stream: tile_group (dequant + HMMA) | stream.cu:489 | `LDS.128 R20, [R28+0x200]` | 2.3% | mio 89%, wait 6% |
| 0x31f0 | stream: cp.async issue | stream.cu:139 | `LDGSTS.E.BYPASS.128 [R29+0x200][R16.64], !P0` | 2.2% | mio 72%, lg 14% |
| 0x3210 | stream: cp.async issue | stream.cu:139 | `LDGSTS.E.BYPASS.128 [R29+0x500][R8.64], !P0` | 2.1% | mio 68%, lg 18% |
| 0x3230 | stream: tile_group (dequant + HMMA) | stream.cu:489 | `LDS.128 R24, [R28]` | 1.6% | mio 92%, wait 3% |
| 0x3300 | stream: tile_group (dequant + HMMA) | mxfp4_tile.cuh:45 | `IMAD.SHL.U32 R28, R26, 0x2, RZ` | 1.5% | short_sb 93%, selected 4% |
