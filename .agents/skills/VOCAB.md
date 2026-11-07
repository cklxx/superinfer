# VOCAB — terms this tree may use

Format: `term — definition — parent node`. Reuse before coining; a new term needs its entry and its
parent node in the same edit. One meaning per term; synonyms are forbidden.

## Measurement

- MEASURED — a number produced by a run whose id is given — root
- MODEL — a number derived from a stated formula, not run — root
- EXTERNAL — a number taken from another project's published result — root
- falsifier — the observation that would make a claim false — root
- provenance — the run id, file, or formula a number comes from — root

## Serving performance

- step — one verify pass plus its draft and post-forward work — performance/step-anatomy
- verify graph — the CUDA graph that carries the target model's forward at verify width — performance/step-anatomy
- AL — acceptance length: tokens emitted per verify step, accepted drafts plus the bonus token — performance/drafter-acceptance
- ITL — inter-token latency, p50 unless stated — performance/load-choice
- chunk gap — spacing between successive decode chunks in the measured trace — performance/load-choice
- budget — the credit the owner has put in, in dollars — performance/serving
- A stack — the vLLM v0.32.0-based defaults, frozen 11-03; runs ≤ 41 — performance/step-anatomy
- B base — vllm#64893's Hopper decode path plus ported superinfer paths, the base since 11-03; runs ≥ 43 — performance/step-anatomy
- significance bar — 2% of tok/s per user, in µs/step or AL — performance/lever-sizing
- bytes floor — MODEL bytes ÷ 4.04 TB/s; a reference, never a target — performance/lever-sizing
- headroom verdict — CONTINUE, PROTOTYPE-ONLY or STOP for one block of the step — performance/lever-sizing
- evidence chain — MODEL → harness → serving stamps → matched step delta → e2e A/B — performance/evidence-chain
- interval test — observed CI must intersect [0.8L, 1.2U] with half-width ≤ ½ the minimum worthwhile gain — performance/evidence-chain
- harness — a standalone timing program for one op or layer outside serving — performance/harness-conditions
- cold L2 — timing with L2 evicted before each launch — performance/harness-conditions
- co-residency — CTAs of two kernels on one SM at the same time, shown by stamps — performance/harness-conditions
- stamps — in-kernel per-CTA start/end timestamps — performance/trace-validity
- synthetic gate — agentx c1 replay with a fixed synthetic acceptance (AL 3.51); speed only — performance/load-choice
- real load — the 862-request replay of recorded agent prefixes; acceptance source on the A stack — performance/load-choice
- real sampler — real160 c1 with real rejection sampling; acceptance by draft position — performance/load-choice
- regime — a decode chunk's class by concurrent decodes: alone, batch 2, batch 3 — performance/load-choice
- run block — one interleaved pair of A and B runs; the unit of A/B variance — performance/ab-design
- A/A drift — the gap between two runs of the same arm on one node — performance/ab-design
- lever — one named change to the step, tracked from sizing to its verdict — performance/lever-sizing
- block — one row of a part's headroom table: a kernel type or phase of the step — performance/lever-sizing
- in-chain carry — a kernel's step saving measured inside the serving chain, not in isolation — performance/evidence-chain
- safe stack — the B-base default bundle of wq_b fold, rowl, regrid and the DSpark temperature graph — performance/step-anatomy
- dense pins — the per-shape DenseFp8Gemm tactic table shipped as `dense-pinned-v*` — performance/step-anatomy
- verify row — one row of the target's forward at verify width; M = 6 at k=5 — performance/verify-width
- c_v — the marginal cost of one verify row, µs/step — performance/verify-width
- c_d — the marginal cost of one drafter position, µs/step — performance/verify-width
- TTFT — first-token latency per request, p50 and p95 over the arm's profiling requests — performance/scorecard
- tau — (AL − 1) / k, the mean fraction of drafted tokens accepted; derived, never measured separately — performance/scorecard
- operating point — the concurrency, temperature and prompt regime a cell was measured at — performance/scorecard
- concurrency — requests in flight on the node during an arm; c1 unless stated — performance/scorecard
- mutant — a deliberately broken variant the gate must reject — performance/correctness-gate
- bitwise — equal in every bit to stock vLLM on the same inputs — performance/correctness-gate

## Drafter

- suffix lookup — a proposer that drafts from repeated context, with no weights — performance/drafter-acceptance
- drafter — the speculative model that proposes tokens — performance/drafter
- no-training drafter — any proposer that needs no gradient step — performance/drafter-acceptance
- DSpark — the served trained block drafter, k=5 — performance/drafter
- every-position acceptance — mean accepted prefix when drafting at every output position, bonus excluded; not AL — performance/drafter-acceptance
- Markov head — DSpark's per-position bias GEMM loop inside the drafter graph — performance/draft-overhead

## MoE

- D — distinct routed experts in one MoE layer of one verify step — performance/moe-cost
- LowBatchMoE — the B base MoE kernel: routed and shared expert in one launch, 264 CTAs resident — performance/moe
- ring kernels — the A stack MoE: w13_ring and w2_ring beside the Humming shared expert — performance/moe

## Kernels and graphs

- PDL — programmatic dependent launch: a kernel starts before its predecessor ends — performance/moe-co-residency
- mHC side pair — the mHC coefficient GEMM and prenorm, run on a side stream beside the attention chain — performance/step-anatomy
- Humming — the shared-expert GEMM kernel — performance/moe
- Engram — the retrieval path whose in-graph all-gather runs inside the verify graph — performance/moe-co-residency
- wgmma descriptor — the shared-memory operand descriptor an MoE consumer loop builds per stage — performance/moe-levers

## Hardware

- H200 SXM — the NVSwitch board; all pairs NV18 — infra/fabric-topology
- H200 NVL — the PCIe/NVLink-bridge variant; no NVSwitch — infra/fabric-topology
- NVLS — NVLink SHARP multicast, present only on some fabrics — infra/fabric-topology
- NV18 — 18 NVLink lanes between a pair, as printed by `nvidia-smi topo -m` — infra/fabric-topology
- alpha — one allreduce latency, meaningless without the fabric and world beside it — infra/fabric-topology

## Process

- PR — a pull request against cklxx/superinfer or metalopscloud/superinfer — infra/pr-discipline
- gate — the test command that must pass before a merge — infra/pr-discipline
- mutant test — an edit to the implementation that the gate must go red on — infra/pr-discipline
- rental — one rented node, priced per hour, destroyed after the run — infra/rental-lifecycle
- credit — the spendable balance field on a Vast account; `balance` can print 0 beside it — infra/offer-pricing
- dph_total — an instance's running rate, GPU rate plus disk — infra/rental-lifecycle
- ingress gate — the download-rate threshold a host must clear before a rental is worth starting — infra/ingress-gate
- double push — one commit sent to both `origin` and `amd` — infra/git-dual-remote
- nudge — one plain English sentence sent to a stalled agent pane, quoted back verbatim — infra/agent-liveness
- ccd — the wrapper that points the coding agent at a non-vendor Anthropic-shaped endpoint — infra/ccd-provider-wrapper
