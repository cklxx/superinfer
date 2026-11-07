# The CPU-side guards that pay for themselves, in order

## The cheap guards, in the order they pay off

smoke on one card before the download ? **~2 GPU-minutes against 195, and 510 GB unspent** ← MEASURED : the download is the thing the smoke guards
plan's own `param_bytes` read locally → card count before any download ← MEASURED(`1102.93 GB` BF16 against a 510.29 GB on-disk checkpoint = 8 cards, not guessable from file sizes)
ops counted by kernel name → **276 of 841 ops over 11 kernel names carry no kernel at all** ← MEASURED; those are the ones that raise on the box, and the audit is CPU-only
an independent agent asked to FALSIFY the session's guarantee list → overturned **four of five claims** in one pass and found a correctness gate that could not run at all ← MEASURED

