# superinfer — design round 1 brief

Repo: `~/projects/superinfer` on this machine. branch `main`, HEAD `9bd9cf2`.
`origin` = git@github.com:cklxx/superinfer.git (private). `upstream` = deepseek-ai/DeepInfer.
You own design in this round. You do not implement worker groups.

## What the owner asked for (his words, translated)

- 「fork 一个 deepinfer 改名字为 superinfer 并且增加好 server 层，可以抄 sglang 的 api 架构设计但是契合 deepinfer」
- Serve three model families on H200: DeepSeek-V4.1-Flash (native today), zai-org/GLM-5.3-Flash
  (321B total / 18B active MoE, hybrid linear attention, 1M context), MoonshotAI/Kimi-K3
  (2.8T MoE, Kimi Delta Attention + Attention Residuals).
- 「接入要优雅 代码质量要求高 api 设计最合理」
- Plus 「初步的 mpk 引擎」 = Mirage Persistent Kernel megakernel path (mirage-project/mirage, branch `mpk`),
  a preliminary integration only, not a full port.
- Later: progressive testing on rented H200 (vast.ai). Round 1 must be runnable with no GPU.

## Verified facts you must start from

1. DeepInfer is OFFLINE inference only. Its README lists what a complete service still needs and does
   not ship: a KV cache system, VE/Prefill/Decode disaggregation, and load balancing across
   data-parallel replicas.
2. DeepInfer claims NVIDIA SM100 and Ascend 950. H200 is SM90 (Hopper). This machine has one
   RTX 4070 Ti SUPER (16 GB), so nothing in round 1 may require Hopper or Blackwell hardware.
3. Kernels already wired in vendor/: FlashMLA, DeepGEMM, DeepEP, DeepSelect; plus TileLang kernels in
   `deepinfer/model_executor/layers/tilelang_ops/`. Submodules are not checked out yet.
4. Only DeepSeek-V4.1-Flash is a supported model today.
5. SGLang source for reference: `~/projects/sglang-ref` (shallow clone).

## Round 1 deliverables, committed on `main`

1. `docs/server-architecture.md` — the server layer design. Map SGLang's shape (HTTP frontend,
   tokenizer manager, scheduler, detokenizer, OpenAI-compatible routes, radix prefix cache, TP/DP/EP,
   PD disaggregation) onto DeepInfer's real modules and call those modules by name. Where SGLang's
   design does not fit DeepInfer, state what replaces it.
2. `docs/openapi.yaml` + `docs/api.md` — external contract. Fewest routes that carry three model
   families, streaming, and PD disaggregation. OpenAI-compatible subset plus native routes. One
   command route per entity, no aliases, no deprecated fields.
3. `docs/internal-api.md` — the signatures each worker group codes against.
4. `docs/parallel-plan.md` — 5 to 7 groups (A..G). Per group: owned paths, public items to fill,
   must-not-touch list, self-run acceptance command.
5. `docs/todo.md` — ordered tasks. Each item: owner group, acceptance command, done-definition.
6. `docs/kernels.md` — the H200 kernel matrix: per model, per kernel, one row: source repo + path,
   what it computes, SM90 status, fallback. Two research reports land separately and will be handed
   to you; write the table structure now and mark unknown cells `TODO(research)`.
7. Compiling skeleton on `main`: every type, enum, protocol and route handler present with its final
   signature and a `raise NotImplementedError("group X")` body. `python -m superinfer.server --help`
   must print usage and `GET /health` must return 200 with no GPU present.
   Server package path: `superinfer/` beside `deepinfer/`. Do not edit `deepinfer/` engine code;
   put every engine call behind one thin adapter module you own.
8. `docs/round1-report.md` — files created, route list and its count, group count, decisions you
   could not make and why, and every command you ran with its real output.

## Constraints

- Python 3.12, Linux, no GPU needed for round 1.
- The engine stays swappable: the server layer talks to one engine interface, DeepInfer is one
  implementation, and a stub engine serves the API in tests without hardware.
- Do not break the existing offline entrypoint; prove it with the command you ran.
- `scripts/gate.sh` must run: import check, route table printout, `pytest -q tests/server`.
- Every `NotImplementedError` carries its group tag. `grep -rn "NotImplementedError" superinfer/` output
  goes in the report so a worker cannot add one silently.

## Rules

- Read before writing: `README.md`, `doc/`, `deepinfer/` entrypoints, `examples/`, and SGLang's
  `python/sglang/srt/entrypoints/http_server.py` and `.../managers/`.
- Commit in small steps on `main`. Push to `origin main` when the round ends.
- Stop when round 1 is committed. Do not start implementing worker groups.
