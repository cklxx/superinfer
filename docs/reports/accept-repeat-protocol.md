# Accept-repeat protocol: three repeats per arm for the 11-01 acceptance rows, 2026-11-07

`ACCEPT-REPEAT: protocol only, not yet run. Needs a 4×H200 node; the script refuses to run
without one. Both arms now run: MODE=prepgraph turns the draft-prep graph off with
SUPERINFER_DSPARK_POST_FORWARD_GRAPH=0. Run 24 did not record its switch, so this reproduces the
graph-off state, not necessarily the mechanism.`

Deliverables: [`superinfer/bench/accept-repeat.sh`](../../superinfer/bench/accept-repeat.sh) and
[`accept_repeat_report.py`](../../superinfer/bench/accept_repeat_report.py). No device time was used to write
them. No number in this document is a new measurement.

## 1. The problem with the rows as they stand

Two 11-01 rows in the [optimization log](../../superinfer/docs/optimization-log.md) rest on one run per arm:

| Row | Evidence | Repeats |
| --- | --- | ---: |
| Draft-prep graph's effect on AL | AL 3.9042 (graph off) vs 3.8621 / 3.8676 (on), **+0.042** | one each |
| Block verification | 862 paired, 3.9169 vs 3.9042, **+0.0127**, threshold 0.078 | one each |

Both are filed `closed`, which is the right call on the *magnitude* — 0.042 and 0.0127 are both
under the 0.078 the 2% bar needs. But "closed below the bar" and "closed because it is noise" are
different claims, and the second one is not currently supported. The only repeat spread we have is
0.0056 (log 11-01, block row, shipped config), which is 7× smaller than 0.042 — so on that one
number the 0.042 looks real, and the row calls it "unattributed" rather than noise.

Same-config drift is also known to be large where it has been checked: run 56's ABBA legs gave
a2/a1 = 0.94 and b2/b1 = 1.16 on output tok/s, and run 58's unpaired arms moved AL
non-monotonically (3.065 → 2.869 → 3.177) across K. One run per arm cannot separate 0.042 from
that.

## 2. What the protocol fixes

Every repeat of an arm is identical except for the run itself:

| Held fixed | Value | Why |
| --- | --- | --- |
| Prompt set | `agent_prompts.py` `SESSIONS`, 8 coding-agent conversations | same content every repeat, so AL is not re-sampled from a different mix |
| Seeds | `SEEDS="0 1 2"` | the sampler's draws are fixed per repeat |
| Temperature | `TEMPERATURE=0.7` | the served default; AL depends on it |
| Max tokens | `MAX_TOKENS=1024` | bounds the run and the output-length mix |
| Draft length | k=5, `draft_sample_method=probabilistic` | the shipped config |
| Interleaving | **ABABAB**, not AAABBB | a drift in node state hits both arms equally |

Interleaving is the part that matters most. The run-24 evidence has each arm measured once, in
sequence, so any node-state drift between the two is indistinguishable from the arm. ABABAB does
not remove drift, it spreads it across both arms.

## 3. The arms

```bash
MODE=block     bash superinfer/bench/accept-repeat.sh OUT
MODE=prepgraph bash superinfer/bench/accept-repeat.sh OUT
```

- **`MODE=block`**: `rejection_sample_method=block` (arm A) vs `standard` (arm B). Both are
  shipped `--speculative-config` values, so this pair runs as-is. **But block rejection turns the
  draft-prep graph off** (log 11-01, block row), and the logged +0.0127 compares it with standard
  rejection *also* graph-off. Run today, the standard arm is the shipped one (graph on), so the
  reference is block vs shipped: 3.9169 − mean(3.8621, 3.8676) = **+0.0520** (run 24, MEASURED),
  which folds the graph effect in. Supplying `PREP_OFF_ENV='SUPERINFER_DSPARK_POST_FORWARD_GRAPH=0'`
  runs the standard arm graph-off and restores the isolated +0.0127 reference. Every reference is
  A − B, the quantity the report computes, and the permutation p is one-sided in the reference's
  direction.
- **`MODE=prepgraph`**: standard rejection with the draft-prep graph off vs on. Reference +0.042.
  `SUPERINFER_DSPARK_POST_FORWARD_GRAPH=0` on the model state's `post_forward_cudagraphs` switch
  (`vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/model_state.py`) turns the graph
  off; the script defaults this arm's graph-off side to it. The switch is default-on on SM90 and
  SM103, the two capabilities where this model state exists, so it is not gated like the serving
  flags. Run 24's arm "disabled the whole post-forward graph" without recording how, so this
  reproduces *a* graph-off state, not provably the one that produced 0.042; a result far from
  +0.042 may mean the old arm disabled more than this switch.

The switch is new. It makes the off state reachable, which is the precondition for measuring the
row; it is not evidence about which switch run 24 used.

## 4. The statistics, and their honest limit

Three repeats per arm buys very little, and the script says so rather than dressing it up:

- The smallest one-sided p an exact permutation test can return on two arms of three is
  **1/C(6,3) = 0.05**, and it needs the arms' ranges to be *fully disjoint*.
- So the reported test is the blunt one — disjoint ranges or not — rather than a t-test, which on
  six values would imply resolution they do not carry.

Verdicts:

| Verdict | Meaning |
| --- | --- |
| `SURVIVES` | ranges disjoint, sign matches the reference. p = 0.05, the floor. |
| `NOISE` | ranges overlap. The one-run difference is not separable from spread. |
| `REVERSED` | ranges disjoint but the sign is opposite to the reference. |
| `INCONCLUSIVE` | fewer than two repeats landed for an arm. |

The verdict line always also reports whether `|diff| ≥ 0.078`, because **a difference can be real
and still not worth shipping** — which is exactly the state both rows are in. `SURVIVES` plus
`threshold 0.078: below` is the expected outcome for the 0.042 row and is not a reason to change
anything; it would only replace "unattributed" with "real but under the bar".

Sample size per measurement is `8 sessions × |SEEDS|` = 24 requests at the default, roughly 6K
drafts. That is well short of the 862-request runs the rows come from. If the observed spread lands
near the 0.042 being tested, raise it — `SEEDS="0 1 2 3 4 5 6 7 8 9"` gives 80 requests per
measurement — before concluding anything from `NOISE`.

## 5. Output

One line, plus the per-repeat values. Examples produced from fixtures on CPU (no device, no
serving) to show both branches:

```
ACCEPT-REPEAT: NOISE graph-off vs graph-on n=3/3 AL 3.8886 (spread 0.0332) vs 3.8759
(spread 0.0359) diff +0.0127 vs reference +0.0420 ranges overlap p=0.200 threshold 0.078: below
  graph-off: 3.9042 3.8710 3.8905
  graph-on: 3.8621 3.8676 3.8980

ACCEPT-REPEAT: SURVIVES graph-off vs graph-on n=3/3 AL 3.9050 (spread 0.0100) vs 3.8650
(spread 0.0100) diff +0.0400 vs reference +0.0420 ranges disjoint p=0.050 threshold 0.078: below
  graph-off: 3.9000 3.9050 3.9100
  graph-on: 3.8600 3.8650 3.8700
```

## 6. Refusing to run without a device

Acceptance is a property of a served model; there is no CPU path, and a fabricated AL would be
worse than no AL. The script checks, in this order, so that configuration mistakes surface on a
laptop while device checks surface on the node:

1. `MODE` set and known; `MODE=prepgraph` defaults its graph-off switch;
2. `nvidia-smi` present and reporting **at least 4 GPUs** (it serves TP4);
3. `vllm` on `PATH`;
4. `node_check.sh --overlay` prints `ALIGN-NODE`.

Each failure exits 2 with `ACCEPT-REPEAT: REFUSED, <reason>`. Verified on this (CPU, macOS)
machine:

```
$ MODE=block bash superinfer/bench/accept-repeat.sh /tmp/out
ACCEPT-REPEAT: REFUSED, no nvidia-smi: this needs a GPU node

$ MODE=prepgraph bash superinfer/bench/accept-repeat.sh /tmp/out
ACCEPT-REPEAT: REFUSED, no nvidia-smi: this needs a GPU node

$ MODE=bogus bash superinfer/bench/accept-repeat.sh /tmp/out
ACCEPT-REPEAT: REFUSED, unknown MODE=bogus, want block or prepgraph
```

## 7. Cost, and what it would settle

Six server boots (3 repeats × 2 arms), each a weights load plus ~24 requests. Budget with
`BUDGET_MIN` (default 240); the loop stops before a repeat that cannot finish in 20 minutes, so a
short budget degrades to fewer repeats and an `INCONCLUSIVE` verdict rather than a truncated run.

What a `MODE=block` run settles today: whether block vs shipped (+0.0520 in run 24) is separable
from spread at n=3; the isolated +0.0127 needs
`PREP_OFF_ENV='SUPERINFER_DSPARK_POST_FORWARD_GRAPH=0'`. Cheap, runs today. No prediction is
made: the only repeat spread on record (0.0056) is one config's, and a `SURVIVES` here would not
say whether block rejection or the graph state carries the gap.

What `MODE=prepgraph` would settle, now that the graph-off state is reachable: whether +0.042 is
real. Note the expected outcome either way leaves the row closed, since 0.042 < 0.078. The value
is in replacing "unattributed" with a measured statement, not in reopening the lever.
