# SPDX-License-Identifier: Apache-2.0
"""P0 readings and frozen grades (PIPELINE.md §5, CLAIMS record 6 + addenda).

CPU only: numpy, no Torch. Times are µs. X comes from CUPTI only; stamp
readings use globaltimer only. The two clocks are never subtracted.
"""

import math
import statistics

import numpy as np

LAYERS, ROUNDS, GRID, PROBE_CTAS = 40, 20, 132, 6  # H200 grid, big_fuse CTAs
GRADED = ("A0", "A1", "A1-noS", "A1-probe", "A1-static")
ARMS = GRADED + ("A1-ahead2",)  # claim-ahead 2: diagnostic, not graded
PIPE_ARMS = ARMS[1:]
S_ARMS = ("A0", "A1", "A1-probe", "A1-static", "A1-ahead2")
MAX_CLAIMS, ROW = 127, 4 * 128  # pipeline.cu kMaxStampClaims, kStampRow
MAX_Q, NB2 = 66, 80
KINDS = {0: "W13", 1: "W2"}

BAND = (41.0, 51.4)  # P0 stand-in X band [U, L]
STATIC_BAND = (41.0, 58.7)
KILL_SAVING = 4.4
A0_CHAIN = (70.9 * 0.9, 70.9 * 1.1)
R1_SHARE = 0.95
# Fixture ruling (b), record 6 addendum: router stand-in so routes are ready
# 9.15 ± 1 µs after the layer fork (serving medians, runs 24/27); the prenorm
# must start before the MoE in >= 95% of layers. Failing either is INVALID.
ROUTER_GAP = (8.15, 10.15)
PRENORM_SHARE = 0.95

PIPE = "moe_pipeline"
PROBE = "r1_probe_kernel"
BIG_FUSE = "mhc_pre_big_fuse"
ROUTE = "route_producer"
ROUTER = "router_proxy"
PRENORM = "hc_prenorm_gemm"  # DeepGEMM sm90_tf32_hc_prenorm_gemm_impl: full SM


class Invalid(ValueError):
    pass


def order(round_index):
    """Cyclic rotation, reversed on odd rounds (as run 31)."""
    k = round_index % len(ARMS)
    arms = ARMS[k:] + ARMS[:k]
    return arms[::-1] if round_index % 2 else arms


def _named(events, key, count):
    rows = sorted((e for e in events if key in e["name"]),
                  key=lambda e: (e["start_ns"], e["trace_event_index"]))
    if len(rows) != count:
        raise Invalid(f"{key}: {len(rows)} kernels, expected {count}")
    return rows


def join_adds(events):
    return [e for e in events if "add" in e["name"] and "BFloat16" in e["name"]]


def cupti_layers(events, arm):
    """Per layer: X = route producer end -> MoE end (A1 family: the pipelined
    kernel; A0: the bf16 add joining routed and shared), and R1 timing."""
    routes = _named(events, ROUTE, LAYERS)
    if arm == "A0":
        ends = sorted(join_adds(events), key=lambda e: e["start_ns"])
        if len(ends) != LAYERS:
            raise Invalid(f"A0: {len(ends)} bf16 join adds, expected {LAYERS}")
    else:
        ends = _named(events, PIPE, LAYERS)
    fuse = _named(events, BIG_FUSE, LAYERS) if arm in S_ARMS and arm != "A1-probe" else None
    if arm == "A1-probe":
        _named(events, PROBE, LAYERS)
        if any(BIG_FUSE in e["name"] for e in events):
            raise Invalid("A1-probe still launches big_fuse")
    pre = sorted((e for e in events if PRENORM in e["name"]),
                 key=lambda e: e["start_ns"]) if arm in S_ARMS else []
    if len(pre) not in (0, LAYERS):
        raise Invalid(f"{len(pre)} prenorm GEMMs, expected 0 (no DeepGEMM) or {LAYERS}")
    routers = _named(events, ROUTER, LAYERS)
    starts = _named(events, "w13_ring", LAYERS) if arm == "A0" else ends
    rows = []
    for i in range(LAYERS):
        ready = routes[i]["end_ns"]
        fork = min(routers[i]["start_ns"], pre[i]["start_ns"] if pre else math.inf)
        if not (i == 0 or ends[i - 1]["end_ns"] <= routes[i]["start_ns"]):
            raise Invalid(f"layer {i}: route producer overlaps the previous MoE")
        if not ready <= ends[i]["end_ns"]:
            raise Invalid(f"layer {i}: MoE ends before routes are ready")
        # Same stream: CUPTI ends may overlap the next start by ~0.1 µs.
        if not routers[i]["start_ns"] < routes[i]["start_ns"]:
            raise Invalid(f"layer {i}: route producer before the router stand-in")
        row = {"layer": i, "X": (ends[i]["end_ns"] - ready) / 1000,
               "moe_start_rel": (starts[i]["start_ns"] - ready) / 1000,
               "router_gap": (ready - fork) / 1000}
        if fuse is not None:
            row["fuse_before_end"] = fuse[i]["end_ns"] < ends[i]["end_ns"]
            row["fuse_end_rel"] = (fuse[i]["end_ns"] - ready) / 1000
        if pre:
            # The prenorm fills its SMs, so it must start before the MoE.
            row["prenorm_first"] = pre[i]["start_ns"] < starts[i]["start_ns"]
            row["prenorm_end_rel"] = (pre[i]["end_ns"] - ready) / 1000
        rows.append(row)
    return rows


def resource_args(event):
    a = event["args"]
    return {"grid": a.get("grid"), "block": a.get("block"),
            "regs": a.get("registers per thread"), "smem": a.get("shared memory")}


def cta_rows(bank, grid=GRID):
    """bank: int64 [stamp_words(grid)] for one layer."""
    return bank[:grid * ROW].reshape(grid, 1 + MAX_CLAIMS, 4)


def stamp_layer(bank, distinct, grid=GRID):
    """Raw-stamp readings for one layer; missing or malformed rows -> Invalid."""
    rows = cta_rows(bank, grid)
    head = rows[:, 0, :]
    start, end, sm, claims = (head[:, k] for k in range(4))
    if (start <= 0).any() or (end < start).any():
        raise Invalid("CTA row unwritten or end before start")
    if (claims > MAX_CLAIMS).any():
        raise Invalid("a CTA consumed more claims than the stamp rows hold")
    events = bank[grid * ROW:]
    x_ready, h_ready = events[0], events[1:1 + MAX_Q]
    combine = events[1 + MAX_Q:1 + MAX_Q + NB2]
    slots = distinct + 2
    if x_ready <= 0 or (h_ready[:slots] <= 0).any() or (combine <= 0).any():
        raise Invalid("x_ready / h_ready / combine event missing")
    claim = rows[:, 1:, :]
    used = np.arange(MAX_CLAIMS)[None, :] < claims[:, None]
    desc, t0, t1, wait = (claim[:, :, k] for k in range(4))
    kind = desc >> 56
    if ((t0[used] <= 0) | (t1[used] < t0[used])).any():
        raise Invalid("claim row unwritten")
    if not np.isin(kind[used], list(KINDS)).all():
        raise Invalid("bad claim kind")
    busy = int((t1 - t0)[used].sum())
    hwait = int(wait[used & (kind == 1)].sum())
    w13 = used & (kind == 0)
    has = w13.any(1)
    first = w13.argmax(1)
    first_x_wait = (wait[np.arange(grid), first][has] / 1000).tolist()
    total = int(claims.sum())
    lo = int(start.min())
    return {
        "sm_ids": len(set(sm.tolist())),
        "end_skew": (int(end.max()) - int(end.min())) / 1000,
        "start_spread": (int(start.max()) - lo) / 1000,
        "span": (int(end.max()) - lo) / 1000,
        "claims": total,
        "claims_max_cta": int(claims.max()),
        "hwait_share": hwait / busy if busy else math.nan,
        "x_ready_rel": (int(x_ready) - lo) / 1000,
        "first_x_wait_med": statistics.median(first_x_wait) if first_x_wait else math.nan,
        "first_x_wait_max": max(first_x_wait) if first_x_wait else math.nan,
        "last_h_ready_rel": (int(h_ready[:slots].max()) - lo) / 1000,
        "last_combine_rel": (int(combine.max()) - lo) / 1000,
    }


def probe_layer(bank, probe, grid=GRID):
    """R1 reading 1 (one clock): each probe CTA starts while our CTA on its SM
    is running. Overlap of the two intervals is a diagnostic."""
    head = cta_rows(bank, grid)[:, 0, :]
    by_sm = {}
    for start, end, sm, _ in head.tolist():
        by_sm.setdefault(sm, []).append((start, end))
    probe = probe.reshape(-1, 4)
    if (probe[:, 0] <= 0).any() or (probe[:, 1] < probe[:, 0]).any():
        raise Invalid("probe stamps unwritten")
    inside = overlap = True
    for p0, p1, sm, _ in probe.tolist():
        ours = by_sm.get(sm, [])
        inside &= any(s <= p0 <= e for s, e in ours)
        overlap &= any(s <= p1 and p0 <= e for s, e in ours)
    return {"probe_inside": inside, "probe_overlap": overlap}


def sample(arm, r, events, banks, probes, distinct=22, grid=GRID):
    layers = cupti_layers(events, arm)
    if arm in PIPE_ARMS:
        for i, row in enumerate(layers):
            row.update(stamp_layer(banks[i], distinct, grid))
            if arm == "A1-probe":
                row.update(probe_layer(banks[i], probes[i], grid))
    return {"round": r, "arm": arm, "layers": layers}


def median(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    return statistics.median(values) if values else None


def summarize(samples, gates, grid=GRID):
    """samples: per (round, arm) dicts with 'layers' (cupti_layers rows merged
    with stamp/probe readings) or 'error'. gates: {name: {ok, reason, kind}};
    a failed "kill" gate (correctness) is KILL, any other failed gate INVALID.
    Returns readings and the frozen verdict."""
    invalid = [f"{k}: {v['reason']}" for k, v in gates.items()
               if not v["ok"] and v.get("kind") != "kill"]
    failed_kill = [f"{k}: {v['reason']}" for k, v in gates.items()
                   if not v["ok"] and v.get("kind") == "kill"]
    by = {(s["round"], s["arm"]): s for s in samples}
    missing = [f"r{r}/{a}" for r in range(ROUNDS) for a in GRADED
               if (r, a) not in by or by[(r, a)].get("error")]
    if missing:
        invalid.append(f"missing or invalid samples: {missing[:8]}"
                       f"{' ...' if len(missing) > 8 else ''} ({len(missing)})")
    xs = {a: [] for a in ARMS}
    per_round = {a: {} for a in ARMS}
    for (r, a), s in by.items():
        if s.get("error"):
            continue
        layer_x = [row["X"] for row in s["layers"]]
        xs[a] += layer_x
        per_round[a][r] = statistics.median(layer_x)
    out = {"X_median": {a: median(v) for a, v in xs.items()}}
    gaps = {f"r{r}/{a}": statistics.median(row["router_gap"] for row in s["layers"])
            for (r, a), s in by.items() if not s.get("error")}
    out["router_gap_per_sample_us"] = gaps
    off = [k for k, g in gaps.items() if k.split("/")[1] in GRADED
           and not ROUTER_GAP[0] <= g <= ROUTER_GAP[1]]
    if off:
        invalid.append(f"fixture: routes-ready - fork outside 9.15 ± 1 in {off[:6]} ({len(off)})")
    for a in S_ARMS:
        flags = [row["prenorm_first"] for (r, b), s in by.items()
                 if b == a and not s.get("error") for row in s["layers"]
                 if "prenorm_first" in row]
        if a in GRADED and flags and sum(flags) / len(flags) < PRENORM_SHARE:
            invalid.append(f"fixture: prenorm before the MoE in "
                           f"{sum(flags) / len(flags):.3f} of {a} layers < 0.95")
    pairs = {}
    for a, b in (("A0", "A1"), ("A1-static", "A1"), ("A1", "A1-noS"),
                 ("A1-ahead2", "A1")):
        d = [per_round[a][r] - per_round[b][r] for r in range(ROUNDS)
             if r in per_round[a] and r in per_round[b]]
        pairs[f"{a} - {b}"] = {"n": len(d), "median": median(d),
                               "positive": sum(v > 0 for v in d),
                               "below_-1": sum(v < -1.0 for v in d),
                               "above_+1": sum(v > 1.0 for v in d), "rounds": d}
    out["paired_per_round_median_us"] = pairs

    def share(arm, key):
        vals = [row[key] for (r, a), s in by.items() if a == arm and not s.get("error")
                for row in s["layers"] if key in row]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    def stat(arm, key, fn=median):
        return fn([row[key] for (r, a), s in by.items() if a == arm and not s.get("error")
                   for row in s["layers"] if key in row])

    out["R1"] = {
        "probe_inside_share": share("A1-probe", "probe_inside"),
        "probe_overlap_share_diag": share("A1-probe", "probe_overlap"),
        "fuse_before_end_share": share("A1", "fuse_before_end"),
        "fuse_before_end_share_static": share("A1-static", "fuse_before_end"),
        "prenorm_first_share": {a: share(a, "prenorm_first") for a in S_ARMS},
    }
    out["secondary"] = {
        arm: {"end_skew_med": stat(arm, "end_skew"),
              "hwait_share_med": stat(arm, "hwait_share"),
              "sm_ids_min": stat(arm, "sm_ids", lambda v: min(v) if v else None),
              "x_ready_rel_med": stat(arm, "x_ready_rel"),
              "first_x_wait_med": stat(arm, "first_x_wait_med"),
              "claims_max_cta": stat(arm, "claims_max_cta", lambda v: max(v) if v else None),
              "moe_start_rel_med": stat(arm, "moe_start_rel"),
              "prenorm_end_rel_med": stat(arm, "prenorm_end_rel"),
              "router_gap_med": stat(arm, "router_gap")}
        for arm in PIPE_ARMS}
    x1, x0 = out["X_median"]["A1"], out["X_median"]["A0"]
    if x0 is not None and not A0_CHAIN[0] <= x0 <= A0_CHAIN[1]:
        out["harness_only"] = f"A0 X {x0:.2f} outside 70.9 ± 10%: no transfer"
    if failed_kill:
        out.update(verdict="KILL", reasons=failed_kill + invalid)
        return out
    if invalid:
        out.update(verdict="INVALID", reasons=invalid)
        return out
    saving = pairs["A0 - A1"]
    r1_probe, r1_fuse = out["R1"]["probe_inside_share"][0], out["R1"]["fuse_before_end_share"][0]
    kills = []
    if saving["median"] < KILL_SAVING:
        kills.append(f"paired saving {saving['median']:.2f} < {KILL_SAVING} µs/layer")
    if r1_probe < R1_SHARE:
        kills.append(f"R1 probe co-residency {r1_probe:.3f} < 0.95")
    if r1_fuse < R1_SHARE:
        kills.append(f"R1 big_fuse-before-end {r1_fuse:.3f} < 0.95")
    if kills:
        out.update(verdict="KILL", reasons=kills)
    elif BAND[0] <= x1 <= BAND[1] and saving["positive"] == ROUNDS:
        out.update(verdict="HIT", reasons=[])
    else:
        out.update(verdict="MISS", reasons=[
            f"X {x1:.2f} vs band {BAND}, A1 < A0 in {saving['positive']}/{ROUNDS}; "
            "continue only on the coordinator's ruling"])
    st = pairs["A1-static - A1"]
    out["static_decision"] = ("static" if st["below_-1"] >= 15 else
                              "dynamic" if st["median"] > 1.0 else "dynamic (tie)")
    xs1 = out["X_median"]["A1-noS"]
    out["secondary_checks"] = {
        "end_skew<=3": out["secondary"]["A1"]["end_skew_med"] <= 3,
        "hwait<=5%": out["secondary"]["A1"]["hwait_share_med"] <= 0.05,
        "X(A1)-X(A1-noS)<=2": x1 - xs1 <= 2,
        f"{grid} SM ids": out["secondary"]["A1"]["sm_ids_min"] == grid,
        "A1-static in its band": STATIC_BAND[0] <= out["X_median"]["A1-static"] <= STATIC_BAND[1],
    }
    return out


# ---- CPU dry run ---------------------------------------------------------------


def _synthetic(arm, x, rng, fuse_late=False, probe_off=False, gap=9.15, pre_late=False):
    events, t = [], 1_000_000
    idx = 0

    def ev(name, start, end, **args):
        nonlocal idx
        idx += 1
        events.append({"name": name, "start_ns": start, "end_ns": end,
                       "trace_event_index": idx, "args": args})

    banks = np.zeros((LAYERS, GRID * ROW + 1 + MAX_Q + NB2), dtype=np.int64)
    probes = np.zeros((LAYERS, PROBE_CTAS * 4), dtype=np.int64)
    for i in range(LAYERS):
        fork = t
        ready = fork + int(gap * 1000)
        ev(ROUTER, fork + 500, ready - 2000)
        ev(ROUTE, ready - 1800, ready)
        xi = x + rng.uniform(-0.5, 0.5)
        end = ready + int(xi * 1000)
        if arm == "A0":
            ev("void ns::w13_ring<int>()", ready + 500, end - 20_000)
            ev("void at::native::vectorized_elementwise_kernel<CUDAFunctor_add<c10::BFloat16>>",
               end - 1000, end)
        else:
            ev(f"void ns::{PIPE}<int, 0, 1, true>(Params)", ready + 500, end,
               grid=[132, 1, 1], block=[384, 1, 1])
            rows = banks[i, :GRID * ROW].reshape(GRID, 1 + MAX_CLAIMS, 4)
            s0 = ready * 7  # a different clock
            for c in range(GRID):
                rows[c, 0] = (s0 + c, s0 + 30_000 + c * 10, c, 3)
                for r in range(3):
                    rows[c, 1 + r] = ((r % 2) << 56, s0 + 100 + r * 1000,
                                      s0 + 900 + r * 1000, 20 if r % 2 else 50)
            banks[i, GRID * ROW:] = s0 + 5000
            if arm == "A1-probe":
                for p in range(PROBE_CTAS):
                    ps = s0 + (40_000 if probe_off else 10_000)
                    probes[i, 4 * p:4 * p + 4] = (ps, ps + 12_000, p * 20, 0)
        if arm in S_ARMS and arm != "A1-probe":
            ps = ready + 1000 if pre_late else fork + 1250
            ev("void sm90_tf32_hc_prenorm_gemm_impl<>", ps, ps + 8000)
            fe = end + 3000 if fuse_late else end - 3000
            ev(f"{BIG_FUSE}_kernel", fe - 12_000, fe)
        if arm == "A1-probe":
            ev(PROBE, end - 15_000, end - 3000)
        t = end + 5000
    return events, banks, probes


def _run(x, fuse_late=False, probe_off=False, drop=None, gates_ok=True,
         kill_gate=True, gap=9.15, pre_late=False):
    rng = np.random.default_rng(0)
    out = []
    for r in range(ROUNDS):
        for arm in order(r):
            if drop == (r, arm):
                out.append({"round": r, "arm": arm, "error": "synthetic drop"})
                continue
            ev, b, p = _synthetic(arm, x[arm], rng, fuse_late, probe_off, gap, pre_late)
            out.append(sample(arm, r, ev, b, p))
    gates = {"resources": {"ok": gates_ok, "reason": "synthetic"},
             "correctness": {"ok": kill_gate, "reason": "synthetic", "kind": "kill"}}
    return summarize(out, gates)


def dry_run():
    base = {"A0": 70.0, "A1": 46.0, "A1-noS": 45.5, "A1-probe": 46.2,
            "A1-static": 47.0, "A1-ahead2": 46.0}
    hit = _run(base)
    assert hit["verdict"] == "HIT", hit.get("reasons")
    assert hit["R1"]["probe_inside_share"][0] == 1.0
    assert hit["R1"]["prenorm_first_share"]["A1"][0] == 1.0
    assert hit["R1"]["prenorm_first_share"]["A0"][0] == 1.0
    assert abs(hit["secondary"]["A1"]["router_gap_med"] - 8.65) < 1e-9  # fork = first kernel start
    assert _run(base, gap=11.0)["verdict"] == "INVALID"
    assert _run(base, gap=8.8)["verdict"] == "HIT"
    assert _run(base, gap=8.4)["verdict"] == "INVALID"
    assert _run(base, pre_late=True)["verdict"] == "INVALID"
    assert hit["static_decision"].startswith("dynamic")
    assert abs(hit["secondary"]["A1"]["hwait_share_med"] - 20 / 2400) < 1e-9
    assert _run({**base, "A1": 66.0})["verdict"] == "KILL"  # saving 4.0
    assert _run({**base, "A1": 55.0})["verdict"] == "MISS"
    assert _run(base, fuse_late=True)["verdict"] == "KILL"
    assert _run(base, probe_off=True)["verdict"] == "KILL"
    assert _run(base, drop=(7, "A1-static"))["verdict"] == "INVALID"
    assert _run(base, drop=(7, "A1-ahead2"))["verdict"] == "HIT"  # diagnostic arm
    assert _run(base, gates_ok=False)["verdict"] == "INVALID"
    assert _run(base, kill_gate=False)["verdict"] == "KILL"
    assert _run(base, kill_gate=False, gates_ok=False)["verdict"] == "KILL"
    assert _run({**base, "A1-static": 44.0})["static_decision"] == "static"
    assert "harness_only" in _run({**base, "A0": 85.0})
    rng = np.random.default_rng(1)
    ev, b, p = _synthetic("A1", 46.0, rng)
    for broken in (lambda e, b: e.pop(3),
                   lambda e, b: b[5].__setitem__(0, 0),
                   lambda e, b: b[5].__setitem__(3, MAX_CLAIMS + 1),
                   lambda e, b: b[5].__setitem__(GRID * ROW + 1 + MAX_Q + 4, 0)):
        e2, b2 = [dict(x) for x in ev], b.copy()
        broken(e2, b2)
        try:
            sample("A1", 0, e2, b2, p)
        except Invalid:
            continue
        raise AssertionError("malformed sample accepted")
    assert sorted(order(0)) == sorted(order(5)) == sorted(ARMS)
    print("grade dry_run PASS: HIT/MISS/KILL(saving, R1 x2)/INVALID(missing, gate), "
          "static decision, A0 transfer flag, malformed CUPTI/stamps rejected")


if __name__ == "__main__":
    dry_run()
