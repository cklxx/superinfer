# GLM / Kimi model plans

`glm53.build_plan` and `kimi_k3.build_plan` turn a checkpoint `config.json` into an exact `plan.ModelPlan`. GLM's schedule
is zero-based, and Kimi's one-based schedule is converted to zero-based. Both validate complete, disjoint attention
partitions. Dense MLPs are a separate layer property. `superinfer/server/dryrun.py` reads the plans for its per-GPU memory
estimate. `h200.py` holds the H200 kernel and precision profiles, following `docs/kernels.md` without moving vendor pins.

Neither family is served: there is no checkpoint/kernel/cache runtime, and `ModelSpec.engine_architecture` is None for both.
The hybrid decoder executor (`runtime.py`) and its worker registration (`worker.py`) had no caller. They were removed in
item 7 (non-goal code); git history under tag `archive/pre-item7` keeps them.
