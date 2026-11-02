"""Grade an N2 v2 pull against the frozen v2 rules (CLAIMS addenda, 2026-11-02).

Usage: python -I grade.py <pulled n2 dir> <sealed pack root> <report.json>
Reads pulled JSON only (untrusted data; never executed). Recomputes admission,
selection, paired grade, placement counts and verdict with the SEALED pack's
n2_metrics.py, then compares with the probe's own result.json. Emits numbers
labelled MEASURED with source file; no interpretation beyond frozen rules.
"""
import hashlib, importlib.util, json, math, statistics, sys
from pathlib import Path, PurePosixPath

pull, pack, report_path = map(Path, sys.argv[1:4])
spec = importlib.util.spec_from_file_location("n2_metrics", pack / "n2_metrics.py")
metrics = importlib.util.module_from_spec(spec); spec.loader.exec_module(metrics)
SEALED_PACK = "a255655c87f049b9d4d8dfc886555a58c5054bffa8c97d56be76c50331d7d07c"
report = {"pull": str(pull), "sealed_pack_sha256": SEALED_PACK, "checks": {}, "measured": {}}
grade = None
adapter_ok = False

def fail(stage, why):
    report["grade"] = "INVALID/BLOCKED"; report["blocked_at"] = stage; report["reason"] = why
    raise SystemExit(finish())

def finish():
    if report.get("grade", "").startswith("N2 ") and not adapter_ok:
        report["recomputed_grade_if_adapter_had_passed"] = report["grade"]
        report["grade"] = "INVALID/BLOCKED"; report["blocked_at"] = "adapter"
        report["reason"] = "adapter exit nonzero despite complete evidence"
    Path(report_path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("GRADE", report.get("grade"), report.get("blocked_at", ""), report.get("reason", ""))
    return 0

def load(name):
    p = pull / "probe" / name
    if not p.is_file():
        return None
    return json.loads(p.read_text())

# 1. Manifest: complete, relative paths, every file hashed, DONE logged.
man = pull / "PULL_SHA256SUMS"
if not man.is_file():
    fail("manifest", "PULL_SHA256SUMS absent: finalization failed")
listed = {}
for line in man.read_text().splitlines():
    digest, name = line.split("  ", 1)
    rel = PurePosixPath(name[2:] if name.startswith("./") else name)
    if rel.is_absolute() or ".." in rel.parts:
        fail("manifest", f"unsafe path {name}")
    listed[str(rel)] = digest
actual = {str(p.relative_to(pull)) for p in pull.rglob("*") if p.is_file()} - {"PULL_SHA256SUMS"}
if set(listed) != actual:
    fail("manifest", f"file set mismatch: {sorted(set(listed) ^ actual)[:10]}")
bad = [n for n, d in listed.items() if hashlib.sha256((pull / n).read_bytes()).hexdigest() != d]
if bad:
    fail("manifest", f"hash mismatch: {bad[:10]}")
report["checks"]["manifest"] = {"files": len(listed), "sha256": hashlib.sha256(man.read_bytes()).hexdigest()}
runlog = (pull / "run.log").read_text() if (pull / "run.log").is_file() else ""
report["verdict_lines"] = [l for l in runlog.splitlines() + [
    l for f in ("runtime.log", "measure.log") if (pull / f).is_file()
    for l in (pull / f).read_text().splitlines()] if "VERDICT" in l or "EXCLUDED" in l or "N2 DONE" in l]
# A failed adapter still invalidates; keep grading raw evidence to locate why.
adapter_ok = "N2 DONE rc=0" in runlog
report["checks"]["adapter"] = "rc=0" if adapter_ok else "FAILED: no 'N2 DONE rc=0'"

# 2. Runtime gates (both phases) must be PASS before anything else counts.
for name in ("runtime-gate.json", "measure-runtime-gate.json"):
    g = load(name)
    if not g or g.get("status") != "PASS":
        fail("runtime", f"{name} missing or not PASS")
report["checks"]["runtime"] = "PASS (both phases)"

# 3. Accuracy admission, recomputed from raw rows with the sealed helper.
shortlist = json.loads((pack / "candidate-admission.json").read_text())["eligible"]
acc, graphs, oracle = load("accuracy.json"), load("graph-accuracy.json"), load("oracle-baseline.json")
if acc is None or graphs is None or oracle is None:
    fail("accuracy", "accuracy/graph-accuracy/oracle-baseline evidence missing")
try:
    adm = metrics.accuracy_admission(shortlist, acc, graphs, oracle)
except ValueError as exc:
    fail("accuracy", f"admission evidence invalid: {exc}")
probe_adm = load("accuracy-admission.json")
if probe_adm is None or probe_adm["eligible"] != adm["eligible"] or probe_adm["excluded"] != adm["excluded"]:
    fail("accuracy", "probe admission disagrees with recomputation")
src = "probe/graph-accuracy.json + probe/oracle-baseline.json"
table = {}
for kind in ("primary", "diagnostic"):
    base = [r for r in graphs if r["kind"] == kind and r["name"] == "baseline"]
    for name in ["baseline", *shortlist]:
        rows = [r for r in graphs if r["kind"] == kind and r["name"] == name]
        table.setdefault(name, {})[kind] = {
            "oracle_full_layer": [[r["oracle_outputs"][i] for r in rows] for i in range(3)],
            "oracle_shared_chain": [[r["shared_chain_oracle"][i] for r in rows] for i in range(3)],
            "vs_baseline_diagnostic": [[r["outputs"][i] for r in rows] for i in range(3)],
            "routed_bitwise": [r["routed_bitwise"] for r in rows],
        }
report["measured"]["accuracy"] = {"source": src, "frozen_oracle_baseline": oracle,
                                  "per_config": table, "admission": {k: adm[k] for k in ("status", "eligible", "excluded")},
                                  "oracle_comparisons": adm.get("oracle_comparisons")}
if not adm["eligible"]:
    res = load("result.json")
    if not res or res.get("verdict") != "REJECTED-ACCURACY":
        fail("accuracy", "all rejected but result.json verdict differs")
    report["grade"] = "N2 REJECTED-ACCURACY"
    report["note"] = "valid completed rejection; no timing collected"
    raise SystemExit(finish())

# 4. Selection: 5 tune pairs per eligible config only; winner = max mean saving.
eligible = adm["eligible"]
tune = {}
for name in eligible:
    rows = load(f"tune-{name}.json")
    if not rows or len(rows) != 5:
        fail("selection", f"tune pairs for {name} missing/incomplete")
    tune[name] = statistics.mean(r["baseline_us"] - r["candidate_us"] for r in rows)
sel = load("selection.json")
expect = max(eligible, key=lambda n: tune[n])
if not sel or sel["selected"] != expect or set(sel["tuning"]) != set(eligible):
    fail("selection", "selection not reproducible from eligible tune pairs")
report["measured"]["selection"] = {"source": "probe/tune-*.json", "tune_mean_saved_us": tune, "selected": expect}

# 5. Held-out 20 pairs: recompute paired bootstrap; must not reuse tune rows.
held = load(f"confirmation-{expect}.json")
try:
    net = metrics.paired_grade(held)
except (ValueError, TypeError) as exc:
    fail("timing", f"held-out pairs invalid: {exc}")
if load("net-grade.json") != json.loads(json.dumps(net)):
    fail("timing", "net-grade.json disagrees with recomputation")
report["measured"]["net"] = {"source": f"probe/confirmation-{expect}.json", **net}

# 6. Diagnostics: recompute baseline live, same-SM and two-ring counts.
rows = load("placement-raw.json")
if not rows or len(rows) != 20:
    fail("placement", "placement-raw.json missing or not 20 replays")
live = same = two = 0
outside = []
for r in rows:
    live += bool(r["baseline"]["shared_live_at_routes"])
    cand = r[expect]
    shared = cand["shared_rows"]
    for a, b, sm, sx in shared[18:]:
        if not (0 < a <= b and sm == sx and 0 <= sm < 1024):
            fail("placement", f"invalid idle shared row in replay {r['replay']}")
    try:
        p = metrics.placement(cand["ring_rows"], shared[:18], expected_shared=18)
    except ValueError as exc:
        fail("placement", f"replay {r['replay']}: {exc}")
    same += p["same_sm_overlap"]; two += p["two_ring_overlap"]
    outside.append(r["paired_decomposition"]["outside_middle_saved_us"])
outside_mean = statistics.mean(outside)
report["measured"]["diagnostic"] = {"source": "probe/placement-raw.json",
    "baseline_shared_live": live, "candidate_same_sm": same, "two_ring_same_sm": two,
    "outside_middle_mean_saved_us": outside_mean,
    "per_replay_net_S_minus_P_plus_dQ_us": [r["paired_decomposition"]["net_saved_us"] for r in rows]}

# 7. Frozen verdict ladder (record 4 + v2 addenda), then compare with probe.
valid = live >= 18 and same >= 18
review = outside_mean < 0
verdict = ("POSITIVE_PRIMARY_PAIRING_REQUIRES_ATTRIBUTION" if valid and net["positive_lower"] and review
           else "POSITIVE_FIXTURE_BOUND" if valid and net["positive_lower"]
           else "NO_POSITIVE_BOUND" if valid else "INVALID_PLACEMENT_OR_BASELINE")
promotion = valid and net["positive_lower"] and net["bar_met"] and not review and two > 0
res = load("result.json") or {}
if res.get("verdict") != verdict or res.get("promotion_bar_met") != promotion or res.get("selected") != expect:
    fail("verdict", f"probe result {res.get('verdict')}/{res.get('selected')}/promo={res.get('promotion_bar_met')} disagrees with recomputed {verdict}/{expect}/promo={promotion}")
report["grade"] = "N2 " + verdict
report["rubric"] = {
    "positive_lower_ci": net["positive_lower"], "ci95_us": net["ci95"],
    "mean_saved_us": net["mean_saved_us"], "prediction_band_MODEL_0_to_8.6_hit": net["prediction_hit"],
    "promotion_bar_4.4us": net["bar_met"], "two_ring_overlap_seen": two > 0,
    "attribution_review_required": review, "promotion_bar_met": promotion,
    "scope": "three-layer clamped proxy, whole-proxy paired delta (not /3); no serving/tok/s claim",
    "still_required_before_default": ["H200 serving b1 A/B", "gsm8k", "long-context accuracy"]}
raise SystemExit(finish())
