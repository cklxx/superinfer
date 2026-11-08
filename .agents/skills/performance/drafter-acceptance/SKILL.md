---
name: drafter-acceptance
description: "Use when a drafter, draft length k, rejection method or no-training drafter is proposed to raise AL. Decides whether it is already closed and what AL it must reach."
version: 1.0.0
---
# drafter-acceptance

Read AL against break-even before building: a no-training proposer must reach AL 3.37–3.47, so suffix lookup's 1.417 rules out a device run ← MODEL, MEASURED(cpu-replay-6d90e9a2)
real load, A stack → AL 3.881; conditional acceptance by position .858/.822/.785/.780/.769 ← MEASURED(run 23)
real sampler, B, k=5 → AL 3.065; P(accept at position) .712/.503/.361/.273/.216 ← MEASURED(run 58)
n-gram / prompt lookup → AL −8 to −21% vs DSpark → closed ← MEASURED(run 15 replay)
k=6 / k=7 with the block-5 drafter → closed ← MEASURED(run 58)
chain vs tree drafts → trees never pay; chain k = 3–4 best ← MEASURED(pre-vLLM study 10-28)
top-k grid / prefix-match sampling → bounded by Σ min(p, q) ← MODEL
temperature 0.6 → AL unmeasured → no AL claim at 0.6

every-position acceptance 1 + 0.782 overstates AL 1.417 by 0.365; it is not AL ← MEASURED(cpu-replay-6d90e9a2)
draft-prep graph on vs off → AL 3.8621/3.8676 vs 3.9042, one run each, unattributed; the off arm has no shipped switch (post_forward_cudagraphs hard-coded True, model_state.py:67) → re-file, do not re-measure ← MEASURED(run 24)

block verification closed → the AL gain did not pay the graph it turns off; k=6/7 closed → no AL lever here, so the next acceptance move is a DSpark fine-tune, and no V4.1 trainer is ready — nothing on this node is open today
block verification repeat ? MODE=block in superinfer/bench/accept-repeat.sh, SEEDS 0–9 : —
verify width, adaptive verification and what a verify row costs → verify-width

k sweep detail → references/k-sweep-run58.md
suffix lookup replay detail → references/suffix-lookup-replay.md
