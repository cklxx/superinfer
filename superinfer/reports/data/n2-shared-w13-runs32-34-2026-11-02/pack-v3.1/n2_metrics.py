# SPDX-License-Identifier: Apache-2.0
"""N2 same-replay placement and paired-net grading (CPU only)."""

import math
import random
import statistics

MIDDLE = 1
ORACLE_FIELDS = ("oracle_outputs", "shared_chain_oracle")


def _positive_count(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def placement(
    ring, shared, expected_ring=264, expected_shared=132, *, sm_id_limit=1024
):
    """Find strict same-SM temporal overlap, including shared + two ring CTAs.

    Rows must come from one identified replay and clock domain; the caller must
    validate that provenance. Array indices identify CTAs, not timestamp equality.
    Duplicate rows are ambiguous evidence and fail closed. Hardware SM IDs can
    be sparse: sm_id_limit bounds the namespace, not the active SM/CTA count.
    """
    for name, value in (
        ("expected_ring", expected_ring),
        ("expected_shared", expected_shared),
        ("sm_id_limit", sm_id_limit),
    ):
        _positive_count(value, name)
    if not isinstance(ring, (list, tuple)) or not isinstance(shared, (list, tuple)):
        raise ValueError("CTA rows must be sequences")
    if len(ring) != expected_ring or len(shared) != expected_shared:
        raise ValueError("missing planned CTA rows")
    for rows, width, name in ((ring, 3, "ring"), (shared, 4, "shared")):
        seen = set()
        for row in rows:
            if (
                not isinstance(row, (list, tuple))
                or len(row) != width
                or not all(type(v) is int for v in row)
            ):
                raise ValueError(f"malformed {name} row")
            if not 0 < row[0] < row[1] or not 0 <= row[2] < sm_id_limit:
                raise ValueError(f"invalid {name} interval/SM ID")
            if width == 4 and row[2] != row[3]:
                raise ValueError("migrated shared interval")
            if tuple(row) in seen:
                raise ValueError(f"duplicate/ambiguous {name} row")
            seen.add(tuple(row))
    one, two = [], []
    for shared_cta, (a, b, sm, _) in enumerate(shared):
        hits = []
        for ring_cta, (c, d, rsm) in enumerate(ring):
            lo, hi = max(a, c), min(b, d)
            if sm == rsm and lo < hi:
                one.append([shared_cta, ring_cta, sm, lo, hi])
                hits.append((ring_cta, lo, hi))
        for j, (first, lo, hi) in enumerate(hits):
            for second, lo2, hi2 in hits[j + 1 :]:
                start, end = max(lo, lo2), min(hi, hi2)
                if start < end:
                    two.append([shared_cta, first, second, sm, start, end])
    return {
        "same_sm_overlap": bool(one),
        "two_ring_overlap": bool(two),
        "one_ring_intervals": one,
        "two_ring_intervals": two,
        "boundary": "conservative thread0 intervals, not full CTA lifetimes",
    }


def paired_grade(pairs, expected=20):
    """Grade complete positive finite arm timings; never infer other gates."""
    _positive_count(expected, "expected")
    if not isinstance(pairs, (list, tuple)) or len(pairs) != expected:
        raise ValueError("incomplete/duplicate confirmation pairs")
    seen = set()
    for row in pairs:
        if (
            not isinstance(row, dict)
            or not {"pair", "baseline_us", "candidate_us"} <= row.keys()
        ):
            raise ValueError("malformed confirmation row")
        index = row["pair"]
        if type(index) is not int or not 0 <= index < expected or index in seen:
            raise ValueError("incomplete/duplicate confirmation pairs")
        seen.add(index)
        for key in ("baseline_us", "candidate_us"):
            value = row[key]
            try:
                valid = (
                    type(value) in (int, float) and math.isfinite(value) and value > 0
                )
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"nonpositive/nonfinite or malformed {key}")
    values = [
        r["baseline_us"] - r["candidate_us"]
        for r in sorted(pairs, key=lambda r: r["pair"])
    ]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite paired saving")
    rng = random.Random(31)
    means = sorted(
        statistics.mean(rng.choices(values, k=expected)) for _ in range(10000)
    )

    def quantile(p):
        position = p * (len(means) - 1)
        lo = int(position)
        hi = min(lo + 1, len(means) - 1)
        fraction = position - lo
        return means[lo] * (1 - fraction) + means[hi] * fraction

    lower, upper = quantile(0.025), quantile(0.975)
    mean = statistics.mean(values)
    median = statistics.median(values)
    if not all(math.isfinite(v) for v in (mean, median, lower, upper)):
        raise ValueError("nonfinite timing summary")
    return {
        "mean_saved_us": mean,
        "median_saved_us": median,
        "ci95": [lower, upper],
        "positive_lower": lower > 0,
        "bar_met": mean >= 4.4,
        "prediction_hit": 0 <= mean <= 8.6,
        "paired_saved_us": values,
        "scope": "three-layer clamped proxy; only middle implementation changes; "
        "no e2e claim",
        "uncertainty": "paired bootstrap mean,10000 resamples,seed31; "
        "assumes exchangeable pairs",
    }


def accuracy_admission(candidates, shared_rows, graph_rows, oracle_baseline):
    """Admit complete finite evidence under the v3 full-FP32 oracle gate.

    Baseline controls (all baseline graph layers, candidate layers 0/2 and the
    frozen oracle_baseline) need finite errors and relL2 <= .01; there is no
    max-error control gate. Only the candidate middle layer is gated: for each
    kind and oracle field, both metrics <= min(.01, 1.10 x the median of the
    five baseline repeats). Routed outputs must be bitwise in every row.

    Args:
        candidates: One to eight unique candidate names.
        shared_rows: Isolated W13 evidence; existing absolute gates unchanged.
        graph_rows: Every primary/diagnostic candidate and five baseline repeats.
            outputs is baseline-discrepancy diagnostics. oracle_outputs and
            shared_chain_oracle each contain three full-FP32 oracle metrics.
        oracle_baseline: Frozen oracle metrics, with three entries each under
            outputs and shared_chain; validated as a control, not a limit.

    Missing/malformed/nonfinite evidence, failed baseline controls, non-bitwise
    routed outputs and undetected mutants invalidate the experiment. A candidate
    middle-layer or isolated-W13 miss excludes that candidate. The caller must
    establish the oracle's full-FP32 provenance.

    """
    if (
        not isinstance(candidates, (list, tuple))
        or not 1 <= len(candidates) <= 8
        or any(not isinstance(n, str) or not n for n in candidates)
    ):
        raise ValueError("invalid candidate shortlist")
    names = list(candidates)
    if len(names) != len(set(names)) or "baseline" in names:
        raise ValueError("invalid candidate shortlist")
    metrics = ("rel_l2", "max_error_over_max_reference")

    def sequence(value, length, label):
        if not isinstance(value, (list, tuple)) or len(value) != length:
            raise ValueError(f"malformed {label}")
        return value

    def metric_pass(row):
        if not isinstance(row, dict) or row.get("finite") is not True:
            raise ValueError("malformed/nonfinite accuracy metric")
        values = [row.get(k) for k in metrics]
        try:
            valid = all(
                type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values
            )
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("invalid accuracy metric value")
        passed = all(v <= 0.01 for v in values)
        if row.get("pass") is not passed:
            raise ValueError("accuracy result disagrees with absolute threshold")
        return passed

    def control(row):
        metric_pass(row)
        return row["rel_l2"] <= 0.01

    if not isinstance(oracle_baseline, dict):
        raise ValueError("missing frozen oracle baseline")
    for key in ("outputs", "shared_chain"):
        reference = sequence(oracle_baseline.get(key), 3, f"oracle baseline {key}")
        if not all(control(row) for row in reference):
            raise ValueError("invalid frozen oracle baseline")
    if not isinstance(shared_rows, (list, tuple)) or not isinstance(
        graph_rows, (list, tuple)
    ):
        raise ValueError("missing accuracy evidence")

    expected_shared = {
        (name, seed, mode)
        for name in names
        for seed in (31, 32)
        for mode in ("production", "placement")
    }
    seen = set()
    failures = {name: [] for name in names}
    for row in shared_rows:
        required = {
            "name",
            "seed",
            "mode",
            "baseline_oracle",
            "baseline_repeats",
            "dropped_half_mutant",
            "vs_baseline",
            "vs_oracle",
        }
        if (
            not isinstance(row, dict)
            or not required <= row.keys()
            or not isinstance(row["name"], str)
            or type(row["seed"]) is not int
            or not isinstance(row["mode"], str)
        ):
            raise ValueError("malformed shared accuracy row")
        key = row["name"], row["seed"], row["mode"]
        if key not in expected_shared or key in seen:
            raise ValueError("unexpected/duplicate shared accuracy row")
        seen.add(key)
        repeats = sequence(row["baseline_repeats"], 5, "shared baseline repeats")
        controls = [control(row["baseline_oracle"]), *[control(r) for r in repeats]]
        if not all(controls):
            raise ValueError("invalid baseline shared accuracy control")
        if metric_pass(row["dropped_half_mutant"]):
            raise ValueError("missing-half negative control was not rejected")
        passed_baseline = metric_pass(row["vs_baseline"])
        passed_oracle = metric_pass(row["vs_oracle"])
        if not (passed_baseline and passed_oracle):
            failures[row["name"]].append(f"shared/{row['seed']}/{row['mode']}")
    if seen != expected_shared:
        raise ValueError("incomplete shared accuracy evidence")

    expected_graph = {
        (kind, name, repeat)
        for kind in ("primary", "diagnostic")
        for name in ["baseline", *names]
        for repeat in (range(5) if name == "baseline" else range(1))
    }
    graphs = {}
    for row in graph_rows:
        required = {
            "kind",
            "name",
            "repeat",
            "outputs",
            "oracle_outputs",
            "shared_chain_oracle",
            "routed_bitwise",
        }
        if (
            not isinstance(row, dict)
            or not required <= row.keys()
            or not isinstance(row["kind"], str)
            or not isinstance(row["name"], str)
            or type(row["repeat"]) is not int
        ):
            raise ValueError("malformed full-graph accuracy row")
        key = row["kind"], row["name"], row["repeat"]
        if key not in expected_graph or key in graphs:
            raise ValueError("unexpected/duplicate graph accuracy row")
        routed = sequence(row["routed_bitwise"], 3, "routed bitwise evidence")
        if not all(type(v) is bool for v in routed):
            raise ValueError("malformed routed bitwise evidence")
        for metric in sequence(row["outputs"], 3, "baseline diagnostics"):
            metric_pass(metric)  # Well-formed only; disagreement is diagnostic.
        for field in ORACLE_FIELDS:
            for metric in sequence(row[field], 3, field):
                metric_pass(metric)
        if not all(routed):
            raise ValueError("routed outputs not bitwise: invalid routed control")
        # Baseline arithmetic (all baseline layers, candidate layers 0/2):
        # v3 control is finite + relL2 <= .01; no absolute max-error gate.
        layers = range(3) if row["name"] == "baseline" else (0, 2)
        if not all(control(row[f][i]) for f in ORACLE_FIELDS for i in layers):
            raise ValueError("invalid full-graph baseline oracle control")
        graphs[key] = row
    if set(graphs) != expected_graph:
        raise ValueError("incomplete full-graph accuracy evidence")
    middle = {
        (kind, field): {
            k: statistics.median(
                graphs[kind, "baseline", r][field][MIDDLE][k] for r in range(5)
            )
            for k in metrics
        }
        for kind in ("primary", "diagnostic")
        for field in ORACLE_FIELDS
    }
    oracle_comparisons = {name: {} for name in names}
    for name in names:
        for kind in ("primary", "diagnostic"):
            out = oracle_comparisons[name][kind] = {}
            for field in ORACLE_FIELDS:
                metric = graphs[kind, name, 0][field][MIDDLE]
                reference = middle[kind, field]
                limits = {k: min(0.01, 1.10 * reference[k]) for k in metrics}
                admitted = all(metric[k] <= limits[k] for k in metrics)
                out[field] = {
                    "layer": MIDDLE,
                    "errors": metric,
                    "baseline_median_errors": reference,
                    "limits": limits,
                    "admitted": admitted,
                }
                if not admitted:
                    failures[name].append(f"graph/{kind}/{field}")

    noise = {}
    for kind in ("primary", "diagnostic"):
        noise[kind] = [
            {
                metric: [min(values), max(values)]
                for metric in metrics
                for values in [
                    [
                        graphs[kind, "baseline", repeat]["outputs"][layer][metric]
                        for repeat in range(5)
                    ]
                ]
            }
            for layer in range(3)
        ]
    comparisons = {}
    for name in names:
        comparisons[name] = {}
        for kind in ("primary", "diagnostic"):
            rows = graphs[kind, name, 0]["outputs"]
            comparisons[name][kind] = [
                {
                    "errors": row,
                    "baseline_repeat_range": noise[kind][layer],
                    "error_over_baseline_repeat_max": {
                        metric: row[metric] / noise[kind][layer][metric][1]
                        if noise[kind][layer][metric][1] > 0
                        else None
                        for metric in metrics
                    },
                }
                for layer, row in enumerate(rows)
            ]
    eligible = [name for name in names if not failures[name]]
    return {
        "status": "PASS" if eligible else "REJECTED-ACCURACY",
        "eligible": eligible,
        "excluded": {n: f for n, f in failures.items() if f},
        "baseline_repeat_ranges": noise,
        "full_layer_comparisons": comparisons,
        "oracle_baseline": oracle_baseline,
        "oracle_comparisons": oracle_comparisons,
        "noise_note": "v3: baseline controls need finite + relL2<=.01 vs oracle; "
        "candidates' middle layer (full layer and shared chain) must be "
        "<= min(.01, 1.10x baseline median of 5 repeats) on both metrics.",
        "baseline_middle_medians": {
            f"{kind}/{field}": value for (kind, field), value in middle.items()
        },
        "run32_primary_baseline_context": {
            "rel_l2_across_three_layers": [0.0047435457818210125, 0.005365562159568071],
            "scaled_max_across_three_layers": [
                0.006465517450124025,
                0.007281553465873003,
            ],
            "middle_rel_l2": 0.0047435457818210125,
            "middle_scaled_max": 0.006726457271724939,
            "scope": "one baseline graph repeat, H200 run32",
        },
    }


def dry_run():
    result = placement([[2, 6, 0], [3, 7, 0]], [[1, 8, 0, 0]], 2, 1)
    assert result["two_ring_intervals"] == [[0, 0, 1, 0, 3, 6]]
    assert not placement([[2, 3, 0]], [[3, 4, 0, 0]], 1, 1)["same_sm_overlap"]
    rows = [dict(pair=i, baseline_us=100.0, candidate_us=94.0) for i in range(20)]
    result = paired_grade(rows)
    assert result["positive_lower"] and result["bar_met"]
    for broken in (
        rows[:-1],
        rows[:-1] + [rows[0]],
        [dict(r, baseline_us=-1.0) for r in rows],
    ):
        try:
            paired_grade(broken)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid timing rows accepted")
    print("N2 CPU PASS: same-SM/triple overlap and fail-closed paired grading")


if __name__ == "__main__":
    dry_run()
