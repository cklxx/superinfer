# Vocabulary — one word, one meaning

Every document, table and code comment uses these words this way. A second meaning is a defect.

## Verdicts (three different things, three different words)

| Word | Means | Produced by | Never means |
|---|---|---|---|
| `LOCAL-CHECK` | the laptop script passed its own checks | `scripts/boot-check.sh` | that renting GPUs is approved |
| `SERVICE-GATE` | the six service criteria are green | `docs/readiness-to-boot.md` §1–6 | anything about kernels |
| `RENTAL` | the decision to rent H200 | `docs/readiness-to-boot.md` final line | a local script result |

`GO` alone is banned in any document or script output. Write `RENTAL: NO-GO`, `LOCAL-CHECK: PASS`,
`SERVICE-GATE: 6/6`.

## Counts (three different tables, three different words)

| Word | Means | Where |
|---|---|---|
| `option` | one entry in an ordered kernel list inside a role | `deepinfer/kernels.toml` |
| `role` | one kernel decision point for a family (attention, moe, kda.decode …) | `kernels.toml` roles, probe role rows |
| `probe row` | one availability check emitted by `superinfer.kernels.probe` | probe output |
| `matrix row` | one row of `docs/kernels.md` | the doc |

Never say "kernel 矩阵" without naming which of the four. The probe emits **two kinds of row**:
kernel rows and role rows; a count is always written as `58 kernel rows + 83 role rows`.

## Engines

| Word | Means |
|---|---|
| `StubEngine` | the test double in `superinfer/engine/stub.py`, no model |
| `DeepInferEngine` | the adapter that drives the real engine through IPC |
| `RouterEngine` | the engine that forwards to instances over HTTP |
| `MPKEngine` | the engine that drives the vendored Mirage MPK runtime; it has a model adapter for qwen3 only, none for the three `model_family` values |

The bare word `stub` is only used for `StubEngine`. A status column says `implemented`, `partial`
or `no backend` — never `stub`.

## Platforms and families

| Word | Means | Values |
|---|---|---|
| `platform` | hardware capability set | `sm90`, `sm100`, `ascend` |
| `model_family` | the checkpoint family | `deepseek_v4_1`, `glm_5_3`, `kimi_k3` |
| `engine` (free string) | the `--engine` flag value | `stub`, `deepinfer`, `router`, `mpk` |

`model_family` is an enum in code; any string field that carries it must validate against the same
three values.

## status words used in traps

| Word | Means |
|---|---|
| `implemented` | the code path runs and is tested |
| `partial` | runs but a named capability is missing |
| `no backend` | constructible, fails at start, message names the missing piece |
| `blocked` | cannot be built here; the doc names the missing external fact |
