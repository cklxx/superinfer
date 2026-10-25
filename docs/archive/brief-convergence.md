# Convergence brief — second o55: freeze a small, stable internal surface

Owner's instruction: 事情越来越多，需要一个明确的、收敛的抽象和框架结构。要求：

- 高内聚。
- 内部 API 稳定，语义独立、明确。
- **尽可能不新增、不改变接口**。只做改进，以及 MPK 的进化。

You are a separate lead from the program lead that is currently merging features. You are the
**architecture convergence owner**. Your product is a frozen interface surface plus the evidence that
the code conforms. You do not add features. You do not chase the backlog.

Repo `~/projects/superinfer`, work in your own worktree cut from `main`. Read `docs/ortho.md`,
`docs/server-architecture.md`, `docs/internal-api.md`, `docs/verify/V1.md`–`V5.md`,
`docs/reviews/*.md`, `docs/okr.md`, `docs/brief-program-lead.md`.

## The problem you are solving

The surface has grown by accretion: a serving layer, an adapter, a registry plus a ports package, a
disagg package, a router, a balance package, an observability package, a kernels package, a lab
package (in flight), sixteen touched `deepinfer/` files, and a kernel table plus three axis value
objects. Nobody can say which of these are the real seams and which are scaffolding. Every round has
added one more module. That is the defect.

## Deliverable 1 — the abstraction model, in one page

`docs/convergence.md`. State what the system is, in at most six nouns, and show where each lives:

1. **Surface** — the external HTTP contract. One owner, one file list.
2. **Engine** — the only thing the surface talks to. One protocol.
3. **Request path** — tokenize, schedule, stream. One direction, no back-calls.
4. **State** — KV blocks, prefix index, rooms. One ownership rule per state kind.
5. **Hardware profile** — precision, kernels, cache format. Pure data, no behaviour.
6. **Experiment** — the lab. Reads the system, never inside it.

For each noun: its public symbols, its invariants, what it may import, and what it must never know.
The test of this page: a new engineer can tell from it where a given change belongs, and where it
does not.

## Deliverable 2 — interface census and freeze

`docs/interface-census.md` plus a machine-readable `docs/interface-surface.yaml`.

1. Enumerate the public symbols of every package under `superinfer/` and every symbol the engine
   layer exposes to it. Count them per package.
2. Classify each: **keep** (a real seam), **merge** (two symbols doing one job), **hide** (make it
   private), **delete** (scaffolding with no caller). Give a one-line reason each. Numbers, not
   adjectives: "62 public symbols; keep 21, merge 9, hide 19, delete 13".
3. Freeze the **keep** set in `docs/interface-surface.yaml`: symbol, signature, semantics in one
   line, and the invariant it must preserve.
4. Write the guard: `tests/server/test_interface_freeze.py` fails when (a) a public symbol exists that
   the YAML does not declare, (b) a declared signature changed, (c) a declared symbol vanished. This
   is the mechanism that makes "no new interfaces" true instead of aspirational.

Rule for every proposed change: **a new interface must delete at least two existing ones, or it is
refused.** State that rule in the YAML header.

## Deliverable 3 — the convergence plan, ordered, with sizes

`docs/convergence-plan.md`. Each item: the symbols it removes or merges, the files touched, LOC, the
test that proves nothing broke, and whether it is mechanical (safe for a worker) or a judgement call
(needs your review). Order them so each step keeps `scripts/gate.sh` green.

Do not implement the deletions yourself in this round. Hand them to the program lead as items with
acceptance commands. You may only add: the two docs, the YAML, the guard test, and
`docs/reports/convergence.md`.

## Deliverable 4 — MPK, confined

`docs/mpk-inside-the-seam.md`, one page. MPK must evolve *inside* the frozen `Engine` protocol:

- which Engine methods it may implement and which it must refuse,
- the single backend boundary it is allowed to add (internal, not public), with its exact signature,
- how its capability differences (batch 1, unified only, compiled-in sampling) are declared as data
  rather than as special cases in the surface,
- what it must never do: add a route, add a request field, call into the surface, or leak a Mirage
  type into a signature.

## Report

`docs/reports/convergence.md`: the census counts, the keep/merge/hide/delete split, the guard test
result (it must fail on a deliberately added symbol, then pass on the real tree — show both), the
ordered plan with total LOC, and the one place where the six-noun model does not fit and you propose
a seventh or refuse it.
