# Suffix lookup replayed on the real-load histories

Source: ~/projects/superinfer/docs/reports/drafter-replay-real-load.md. 93 histories, prompt p50 79,444 tokens, 1918 output tokens (0.8% of the load's 236,469).

k3 / k6 → AL 1.369 / 1.417 (k6 adds nothing over k5) ← MEASURED(cpu-replay-6d90e9a2)
conditional acceptance by position → .388 .589 .587 .585 .627; position 1 is the cliff ← MEASURED(cpu-replay-6d90e9a2)
prompt cut to last 1024 tokens → AL 1.168 ← MEASURED(cpu-replay-ca3f838d)
--max-suffix 4 / 16 / 32 → identical counts ← MEASURED(cpu-replay-6d90e9a2)
output length 1–15 / 16–63 / ≥ 64 → AL 2.574 / 1.288 / 1.109 ← MEASURED(cpu-replay-6d90e9a2)
served mix mean 274 output tokens → expected AL lower than 1.417 ← MEASURED(real-load selection.txt: mean 274)
break-even, drafting removed (step 7341 µs) → AL 3.467; whole post-forward removed (7138) → 3.371 ← MODEL (AL 3.88 × step′ / 8215)
host lookup cost → not modelled; raises the bar
withdrawn → 0.131 per position (1024-token tail, plain role tags)
