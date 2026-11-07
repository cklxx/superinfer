# Skill tree: how a senior inference engineer writes a node

A skill is a **node**. A node answers one question and links to its children. Nothing else.

## 0. Stance, which matters more than any rule below

The reader is a strong engineer who has never seen this system. A node earns its place by handing
him the **judgement** an experienced performance engineer would state out loud, not by handing him
a table he must interpret. Format is cheap to satisfy; stance is the thing being read.

Every node opens with one stance sentence: **if he can only look at one number, which one, and what
does it rule out.** The rest of the node supports or qualifies that sentence.

Three questions a node must answer, in this order:

1. **What do I look at first** — the number that decides the direction, and why it is the one.
2. **What will fool me** — the trap: which reading looks convincing and is not, with the number that
   exposes it (unpaired runs, a different base, a single-GPU slice, a synthetic sampler, node spread).
3. **Where is the boundary** — the threshold at which a senior engineer stops and changes the plan.

What fails this and gets rewritten:

- A datum with no direction. `A → B → 598.8 vs 437.8 tok/s p50 synthetic (×1.37, unpaired)` tells him
  nothing about what to do. **Good**: `A→B 的 1.37× 是两次未配对 run，节点抖动 6% 吃掉大半，别拿它做
  小数点后比较；先看 verify 图——它占单步 82%，不改它最多拿走剩下 18% ← MEASURED(runs 43/41)`.
- A caveat parked in a plain line. `mHC side pair inflates ~4 µs/layer ← MEASURED(1×H200 NVL)` reads
  as a fact. **Good**: `这条是在 1×H200 NVL 上量的，搬到 4×SXM 只能当方向，不能当收益；要数字就重测
  一分钟 ← MEASURED(1×H200 NVL, si-attn 11-06)`.
- A threshold without an owner. `≥ 85% of 4.04 TB/s ? STOP` — who stops, on what evidence, and what
  replaces the idea. **Good**: `同族 kernel 已到 85% 带宽就别再优化它，去改调度；没到 60% 说明方案本身错
  了，别调参 ← 4.04 TB/s 实测(1×H200)`.

A node is finished when a senior engineer reading it would say "yes, that is the judgement" — not
when it satisfies the bullet list. Where the two disagree, the judgement wins and the format yields.

## 1. Node shape


```
.agents/skills/<category>/<node>/SKILL.md     # the node: <= 60 lines
.agents/skills/<category>/<node>/references/<topic>.md   # detail, loaded only when needed
```

`SKILL.md` frontmatter:

```yaml
---
name: <node>
description: "Use when <trigger>. <one line: what the node decides.>"
version: 1.0.0
---
```

The `description` is the only text loaded before the node is used. It must name the trigger in the
owner's own words and say what the node decides. If a reader cannot tell from the description whether
the node applies, the description is wrong.

## 2. Statements

Every line in the body is a **relation**, not prose. One of:

```
<concept> → <consequence>            # a fact about the system
<condition> ? <node> : <node>        # a routing decision between children
<claim> ← <evidence>                 # a number and where it came from
```

Rules:

- No paragraphs. No tense. No narration of what was tried and abandoned unless it is a closed
  question a reader will re-open (then it is a `condition ? :` line).
- Every number carries its provenance: `MEASURED(run 58)`, `MODEL`, `EXTERNAL`. A number without
  provenance is deleted.
- A fact lives in exactly **one** node. Other nodes link to it; they never restate it. Duplication
  is context pollution and is the main failure mode of this tree.
- No adjectives that carry the judgement ("robust", "efficient", "clean"). Replace with the number
  or the mechanism.

## 3. Tree

- `TREE.md` at `.agents/skills/<category>/` lists each node with its parent, one line each:
  `<node> ← <parent> — <the one question it answers>`.
- A child does not repeat the parent's rules; it assumes them.
- A node with no children and nothing to route is a leaf and must be under 30 lines.

## 4. Progressive disclosure

- `SKILL.md` holds only what is needed to decide *whether* and *where* to go deeper.
- Everything else goes in `references/`, one file per topic, named by the question it answers
  (`references/why-alpha-dominates.md`, not `references/notes.md`).
- A node may not inline a reference. It links it by path with the question it answers.

## 5. Vocabulary

`VOCAB.md`, beside this file at `.agents/skills/`, holds every term the tree uses, one line each: `term — definition — parent node`.

- Reuse before coining. A new term needs an entry **and** a parent node in the same edit.
- One meaning per term, one term per meaning. Synonyms are forbidden: they split the tree.
- A term with no node is a note, not a term: delete it.

## 6. Refining (the loop each builder runs)

1. Read the source material for the builder's own domain only.
2. Extract claims. Drop any claim whose falsifier you cannot state.
3. Route each claim to the node that answers it; create a node only when two claims share a question.
4. Write the relation line with provenance; move detail to a reference.
5. Delete what is now duplicated or unproven.
6. Update `TREE.md` and `VOCAB.md` in the same pass.

Never grow a node to hold a second question. Split it and link.
