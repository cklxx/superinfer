# Review brief — a fresh o55 checks one design claim

Repo `~/projects/superinfer`, worktree cut from `main`. Read-only review plus one report. You may add
a prototype under `docs/prototypes/` to prove a point; you change no production file.

## The owner's stated design, in his words

「我们的设计是复用 deepinfer，并且重构成我们 mpk 专用的引擎，然后上层也能接 vllm，并且没有任何的
overlap。现在符合预期吗？」

Break that into four separate claims, because they can fail independently:

1. **The compute substrate is DeepInfer, reused rather than replaced.** We did not rewrite the model
   execution; we sit on top of it and change it only where precision or arch selection required it.
2. **The engine layer is shaped for MPK.** The thing we build is an MPK-dedicated engine, meaning the
   engine seam, buffering and lifecycle are designed around a persistent-kernel backend, not around a
   per-op launcher.
3. **The layer above can also drive vLLM.** The serving layer attaches to an engine protocol, and vLLM
   could be one implementation of it without changing the serving layer.
4. **No overlap.** No responsibility is implemented twice across those three (e.g. two tokenizers, two
   schedulers, two KV owners, two sampling paths).

## What to do

For each claim, produce a verdict **符合 / 部分符合 / 不符合**, with `file:line` evidence, and say what
the smallest change would be to make it true.

Then answer the questions that decide whether the shape is real:

- **Claim 1**: count how many `deepinfer/` files we touched and why (the D-19 allowlist), and judge
  whether those edits are "reuse with precision adapters" or "a fork drifting from upstream". Give the
  number that decides it: files touched, LOC, and how many of them are selector/precision plumbing
  versus model logic.
- **Claim 2**: read `superinfer/engine/mpk.py`, `superinfer/engine/base.py`, and the DeepInfer adapter.
  Does the `Engine` protocol express what MPK needs (persistent launch, compiled-in sampling, backend
  buffer ownership), or does it still assume a per-request launcher? Name the methods that would have
  to change and the ones MPK must refuse.
- **Claim 3**: the strongest test is a prototype. Write `docs/prototypes/vllm_engine.py` — a class that
  implements the `Engine` protocol against vLLM's API surface as you read it from
  `vllm-project/vllm` (`vllm/engine/llm_engine.py`, `vllm/v1/engine/*`), with vLLM absent so it cannot
  run; it must type-check/import-cleanly against our protocol and be accepted by
  `tests/server/engine_contract.py`'s `check_engine` when given a fake vLLM. If the protocol cannot
  express vLLM without a change, that is the finding: name the missing method or field.
- **Claim 4**: build an overlap table. For each responsibility — tokenization, chat templating,
  scheduling, KV block ownership, sampling/argmax, structured output, prefix cache, PD transport,
  metrics — say who owns it today (our code, DeepInfer, or nobody) and what would own it if vLLM were
  attached. Flag every row where attaching vLLM would create two owners. Then say which of those must be
  resolved by a contract (the engine owns it) rather than by discipline.

## Rules

- Do not implement the vLLM backend beyond the prototype. Do not change the `Engine` protocol.
- Every claim needs a command or a `file:line`. A verdict with no evidence is refused.
- `scripts/gate.sh` stays green, because you only add docs and the prototype.

## Report

`docs/reports/arch-intent.md`:

1. The four verdicts in a table, one line of evidence each.
2. The number that decides claim 1: files / LOC / how many are plumbing.
3. The methods MPK must refuse and the methods it needs that do not exist yet.
4. The prototype's result — imported cleanly against the protocol, or the exact missing surface.
5. The overlap table with two-owner rows flagged, and the contract decision each needs.
6. One paragraph: what would have to be true for the owner's sentence to be exactly true, and how far
   we are from it today in counts.

---

## Correction from the owner (supersedes claim 3 and claim 4 as written)

His words: our core work is **kernel orchestration and optimization, especially in the decode stage**.
**MPK is an execution runtime that plugs into vLLM**, so we reuse vLLM's serving infrastructure and only
replace the execution path with MPK.

That inverts the direction the code was built in. The intended shape is:

```
vLLM (API server, scheduler, KV manager, tokenizer)   ← reuse, do not rebuild
   └── an execution runtime boundary inside vLLM's worker
         └── MPK: persistent-kernel decode orchestration (~ our core work)
```

not:

```
our own server (8 routes, router, balance, disagg)    ← we built this
   └── an Engine protocol
         └── DeepInfer  |  MPK  |  vLLM (as one more backend)
```

So add a fifth and sixth verdict to the report:

5. **Is our serving layer redundant under the intended shape?** Measure it: LOC per package that vLLM
   already provides (API surface, routing, balancing, disagg protocol, request lifecycle), and say
   plainly how much of the 8,761 LOC of `superinfer/` would be deleted if vLLM serves.
6. **Is MPK built as a runtime or as a server-side engine?** Judge by its interface: does it own decode
   stepping and its own buffers behind a vLLM worker boundary, or does it implement our `Engine`
   protocol's request lifecycle (which vLLM would already own)? Name the shape it should take and the
   shape it has.

Also state the integration surface MPK must provide to live inside vLLM (worker/model-runner entry,
attention backend, KV cache interface, sampling hand-off), each with the vLLM `file:line` you read, and
whether our current code contains anything that could serve as it.


## Owner constraint (latest)

The thin API we have now is accepted as-is: 「当前的薄 API 可以的没问题先不着急改呢」. Any recommendation
that would remove or widen the external surface is recorded as a note, not as work. The review stays
read-only.
