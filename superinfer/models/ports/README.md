# GLM / Kimi worker ports

The CPU implementation supplies exact model plans, decoder dispatch and in-memory registration.
It does **not** yet supply a concrete checkpoint/kernel/cache runtime. Neither family is enabled
in `ModelSpec.engine_architecture`; registering a name is insufficient to serve a model.

`glm53.build_plan` consumes GLM's zero-based schedule. `kimi_k3.build_plan` converts the HF
one-based schedule to zero-based indices. They validate complete, disjoint attention partitions.
Dense MLPs are a separate layer property. All dimensions come from the cited research config
tables; the default H200 kernel choices follow `docs/kernels.md` without moving vendor pins.

Only a spawned engine worker calls `worker.register_models(runtime_factory,
expert_parallel=...)`, after its GPU environment is set. The factory receives
`(model_path, model_cfg, skip_load, plan, profile)` and must return a `torch.nn.Module` owning
the loaded checkpoint and implementing `PortRuntime`, `allocate_output` and `sample`.
DeepInfer's model registry is extended in that process's memory. Existing architectures remain
available. HTTP imports and CPU plan inspection load no torch, deepinfer or mirage modules.

`HybridPort.forward(kv_caches, input_metadata, hidden_states=None)` dispatches attention and MLP
operations. For both sublayers the runtime's `prepare`/`complete` must implement the actual mHC
or AttnRes residual equations, with normalization at the checkpoint's exact locations. `prepare`
may update the transient residual object; `complete` returns hidden states and the new residual
object. `head` must return DeepInfer's `CausalLMForwardOutput`, not raw logits. The runtime must
resolve prompt/decode embeddings, output selection and sampling using the supplied metadata.
KDA recurrent and convolution state, MLA/index caches, exact-position snapshots, allocation,
abort and fork all belong to that runtime. This executor does not emulate state retention.

The worker must resolve its profile's kernel implementations against actual built/probed
availability; a missing required path raises instead of choosing an unlisted implementation.
EP cannot silently fall back to TP. Kimi's profile is text-only, 32K context, 16 H200 GPUs and
prefix reuse disabled. Its native AttnRes and latent-MoE tail fusion are not SM90 choices.
GLM's profile uses the 1M checkpoint limit, which still needs capacity/accuracy validation.
MTP is recorded in the plan but is not executed by this target-only port.

The concrete remaining work and exact `TODO(h200)` entries are in `docs/reports/group-E.md`.
