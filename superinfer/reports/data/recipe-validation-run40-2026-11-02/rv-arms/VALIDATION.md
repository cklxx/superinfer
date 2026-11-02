# Default-off arms (vs the core phase's defaults on this node)

| Check | Measured | Bound | OK |
| --- | --- | --- | --- |
| overlay re-installed: ALIGN-NODE PASS | overlay: 19 vLLM files from 9cecfec20 (vs import 62c3b60f), nothing else changed | ALIGN-NODE PASS | PASS |
| [n6] bench server: live (ranks mapping; log lines TP0..3; ignored warnings) | 4; [1, 1, 1, 1]; 0 | 4; exactly 1 each; 0 | PASS |
| [n6] prod server: live (ranks mapping; log lines TP0..3; ignored warnings) | 4; [1, 1, 1, 1]; 0 | 4; exactly 1 each; 0 | PASS |
| [n6] synthetic gate p50 vs defaults (MEASURED, same node, not interleaved; reported) | 370.7 vs 368.9 = 1.0048 (avg 360.7 vs 359.9); AL median 3.52 | reported | PASS |
| [n6] gsm8k with the arm on | 248/250 vs defaults 248: net +0, flips 0, invalid 0 | ≥ 241/250, |net| ≤ 2√flips = 0.0 | PASS |
| [n6] long context with the arm on | 383/384 vs defaults 383: net +0, flips 0, invalid 1 | ≥ 381/384, |net| ≤ 2√flips = 0.0 | PASS |

ARM-n6 PASS

Steps:

```
step	rc	seconds
overlay	0	4
serve-bench	ready	230
n6:bench	0	940
serve-prod	ready	140
n6:gsm8k	0	100
n6:longctx	0	103
```

RV-ARMS PASS
