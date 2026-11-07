# The two properties the sharded Markov argmax rests on

Source: superinfer/kernels/draft_markov/test_shard_equivalence.py (CPU, 33 tests), CLAIMS.md records 1–2.

tie rule → CLAIMS.md says lowest global vocabulary id wins; _global_pick_kernel breaks ties on lowest rank (return_indices_tie_break_left=True) → the two agree only because shards are assigned in increasing vocabulary order
vocabulary split V // tp → truncates; at V=23, tp=4 it covers 20 of 23 ids and the top three are unreachable, so the argmax is silently wrong whenever the winner lives there ← MEASURED(floor-split mutant)
shipped configuration → V 129280 divides evenly by 4 and 8 → nothing wrong today; check_markov_shard.py still uses the floor split
the CPU test reimplements the reduction in Python ? it pins what the rule must be : it does not cover the Triton kernel — flipping return_indices_tie_break_left leaves it green
bitwise agreement with stock → check_markov_shard.py on device, not this file
noise is a deterministic stand-in, not gumbel_noised_argmax; bf16 rounding modelled, not the kernel's fp32 summation order → equivalence needs only that both paths draw the same noise for the same global id
