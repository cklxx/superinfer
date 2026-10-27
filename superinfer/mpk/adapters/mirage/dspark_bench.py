"""CPU rehearsal and reduction of recorded DSpark device steps; see docs/bench-dspark.md.

The CPU executor (dspark_executor) produces deterministic verification observations. Device
durations remain unavailable on CPU; actual routing and collective counts are reduced here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from superinfer.mpk.adapters.mirage import single_card as sc

ROOT = Path(__file__).resolve().parents[4]
ALPHA_REPORT = ROOT / "docs/reports/artifacts/alpha-measured-8xh200.json"
# DSpark runs inside the one- and eight-card engines; single_card.LAYOUTS also has world 4, which DSpark does not run
LAYOUTS = (1, 8)
FIXED_K = (1, 2, 4, 8)
VARIABLE_CAP = max(FIXED_K)
VARIABLE_POLICY = "argmax_L (1 + sum_j<=L prod_i<=j confidence_i) / measured_step_ms[L]"
POLICIES = tuple(("spec_fixed", k) for k in FIXED_K) + (("spec_confidence", VARIABLE_CAP),)
ON_CARD = ("record paired base/DSpark greedy requests on the same checkpoint and prompts with fixed k=1,2,4,8 "
           "and confidence cap=8; log every measured decode step's draft/target ids, confidences, routed expert "
           "ids per layer, actual collective count and device duration; pass --observations FILE")
SPEC_FIELDS = ("spec_acceptance_rate", "spec_tokens_per_step", "spec_expert_token_pairs",
               "spec_wasted_expert_token_pairs", "spec_unique_experts", "spec_decode_ms",
               "spec_ms_per_accepted_token", "spec_ms_per_committed_token", "spec_collectives_per_step",
               "spec_collective_ms_per_step", "spec_collective_ms_per_accepted_token", "spec_ids_equal_base",
               "spec_verify_len_hist", "spec_steps", "spec_by_k")


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def integer(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def read_json(path: Path) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"nonfinite JSON value {value}")

    return json.loads(path.read_text(), parse_constant=reject)


def alpha_report(path: Path) -> dict[str, Any]:
    report = read_json(path)
    require(positive(report["alpha_us"]), "alpha report needs a positive measured alpha_us")
    require(report["world"] == 8 and report["payload_bytes"] == 10240, "alpha report is not the 8xH200 10240-byte measurement")
    require(report["measured_on"] == "8xH200 NV18" and "NCCL" in report["method"], "alpha report lacks the measured NCCL provenance")
    # Check the machine-readable transcription against the measured source table, not sc.ALPHA_US.
    source = (ROOT / "docs/reports/alpha-measured-8xh200.md").read_text()
    row = next(line for line in source.splitlines() if line.startswith("| 500 back-to-back,"))
    measured = float(row.split("|")[4].strip().strip("*"))
    require(report["alpha_us"] == measured, "alpha report disagrees with the measured source table")
    return {**report, "report": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def empty_spec(mode: str, k: int) -> dict[str, Any]:
    # The same timing/verification fields as single_card's report, never zero-fill absent observations.
    report = sc.report_metrics([], sc.PROTOCOL, mode=mode, verification_steps=[])
    report.update({key: None for key in ("verification_steps", "verified_tokens", "rejected_tokens", "itl_resolution")})
    report["acceptance_rate_by_confidence_bucket"] = None
    return {**report, "spec_method": "dspark", "draft_tokens": k,
            "spec_policy": "fixed" if mode == "spec_fixed" else VARIABLE_POLICY,
            **dict.fromkeys(SPEC_FIELDS), "spec_on_card_step": ON_CARD}


def selected_length(confidences: list[float], curve: list[float]) -> int:
    survival, expected = 1.0, 1.0
    scores = [expected / curve[0]]
    for confidence, duration in zip(confidences, curve[1:], strict=True):
        survival *= confidence
        expected += survival
        scores.append(expected / duration)
    return max(range(len(scores)), key=scores.__getitem__)  # shortest prefix wins a tie


def ids(value: Any) -> bool:
    return isinstance(value, list) and all(integer(item) for item in value)


def reduce_mode(record: dict[str, Any], protocol: sc.Protocol, world: int, mode: str, k: int,
                topk: int, experts: int, layers_count: int, alpha_us: float, collectives: int, *, cpu: bool = False) -> dict[str, Any]:
    """Reduce complete request logs, never infer routing or acceptance from probability estimates."""
    require(record["mode"] == mode and record["draft_tokens"] == k, "observation policy differs from the sweep")
    reps = record["reps"]
    require(len(reps) == protocol.reps, "observation rep count differs from the protocol")
    steps, timelines, fanout, durations, collective_counts = [], [], [], [], []
    verify_hist = [0] * (k + 1)
    for rep in reps:
        base_ids, output_ids = rep["base_ids"], rep["output_ids"]
        require(ids(base_ids) and ids(output_ids) and len(base_ids) == len(output_ids) == protocol.out,
                "observation output length differs from the protocol")
        require(base_ids == output_ids, "speculative output differs from paired base ids")
        require(rep["ttft_ms"] is None if cpu else positive(rep["ttft_ms"]),
                "CPU TTFT must be null; device observation needs measured TTFT")
        elapsed = 0.0 if cpu else rep["ttft_ms"] / 1000
        timeline = [(0.0, -1), (elapsed, protocol.prompt)]
        committed = [output_ids[0]]
        require(bool(rep["steps"]), "observation contains no decode steps")
        for step in rep["steps"]:
            draft, target, confidence = step["draft_ids"], step["target_ids"], step["confidences"]
            require(ids(draft) and ids(target), "observation token ids must be nonnegative integers")
            length = len(draft)
            require(length <= k and len(target) == length + 1 and len(confidence) == k,
                    "observation draft or target row count differs from its cap")
            require(all(type(c) in (int, float) and math.isfinite(c) and 0 <= c <= 1 for c in confidence),
                    "observation confidence is not finite in [0,1]")
            remaining = protocol.out - len(committed)
            require(remaining > 0, "observation has decode steps after the output budget")
            if mode == "spec_fixed":
                require(length == min(k, remaining - 1), "fixed observation has the wrong draft length")
            else:
                curve = step["measured_step_ms_by_L"]
                require(len(curve) == k + 1 and all(positive(v) for v in curve),
                        "variable policy requires a measured step curve for every L")
                require(length == min(selected_length(confidence, curve), remaining - 1),
                        "variable observation does not follow the measured confidence policy")
            accepted = next((i for i, (a, b) in enumerate(zip(draft, target, strict=False)) if a != b), length)
            require(integer(step["accepted_tokens"]) and step["accepted_tokens"] == accepted,
                    "accepted count disagrees with strict greedy verification")
            committed.extend(target[:accepted + 1])
            require(committed == output_ids[:len(committed)], "step tokens disagree with recorded output ids")
            require((step["duration_ms"] is None and bool(step.get("duration_ms_note"))) if cpu else
                    positive(step["duration_ms"]), "decode step has no measured device duration or CPU unavailability note")
            require(integer(step["collectives"]), "decode step has no measured collective count")
            require(step["collectives"] >= (2 * layers_count + 1 if cpu and world == 8 else collectives) and (world != 1 or step["collectives"] == 0),
                    "decode collective count is incompatible with the release layout")
            layers = step["expert_ids"]
            require(isinstance(layers, dict) and set(layers) == {str(i) for i in range(layers_count)},
                    "decode step must record routed expert ids for every target layer")
            pairs = wasted = 0
            unique, local_pairs = {}, [0] * world
            for layer, routes in layers.items():
                require(len(routes) == length + 1, "expert row count must include the golden row and verified drafts")
                for row in routes:
                    require(ids(row) and len(row) == topk and len(set(row)) == topk and max(row) < experts,
                            "routed expert ids disagree with release top-k or expert count")
                    for expert in row:
                        local_pairs[expert // (experts // world)] += 1
                unique[layer] = len({expert for row in routes for expert in row})
                pairs += len(routes) * topk
                # Golden + accepted rows contributed committed target tokens; the suffix was wasted.
                wasted += (length - accepted) * topk
            steps.append(sc.VerificationStep(tuple(confidence[:length]), accepted))
            fanout.append({"k": length, "target_rows": length + 1, "expert_token_pairs": pairs,
                           "wasted_expert_token_pairs": wasted, "unique_experts_by_layer": unique,
                           "expert_token_pairs_by_rank": local_pairs})
            verify_hist[length] += 1
            durations.append(step["duration_ms"])
            collective_counts.append(step["collectives"])
            elapsed += 0.0 if cpu else step["duration_ms"] / 1000
            timeline.append((elapsed, protocol.prompt + len(committed) - 1))
        require(len(committed) == protocol.out, "observation does not finish the output budget")
        if not cpu:
            timelines.append(sc.stats(timeline, protocol.prompt, protocol.out))
    report = sc.report_metrics(timelines, protocol, mode=mode, verification_steps=steps)
    accepted = report["verified_tokens"] - report["rejected_tokens"]
    committed_count = accepted + len(steps)
    decode_ms = None if cpu else sum(durations)
    collective_ms = sum(collective_counts) * alpha_us / 1000
    by_k = {}
    for length in range(k + 1):
        indices = [i for i, row in enumerate(fanout) if row["k"] == length]
        n = len(indices)
        a = sum(steps[i].accepted_tokens for i in indices)
        by_k[str(length)] = {
            "verification_steps": n, "verified_tokens": n * length,
            "accepted_tokens_per_step": a / n if n else None,
            "spec_acceptance_rate": a / (n * length) if n * length else None,
            "spec_expert_token_pairs": sum(fanout[i]["expert_token_pairs"] for i in indices),
            "spec_wasted_expert_token_pairs": sum(fanout[i]["wasted_expert_token_pairs"] for i in indices),
            "spec_unique_experts": [fanout[i]["unique_experts_by_layer"] for i in indices],
        }
    return {**empty_spec(mode, k), **report, "draft_tokens": k, "spec_on_card_step": (
                "record CUDA-event draft/target/verify/commit iteration durations and TTFT in the on-card DSpark step log"
                if cpu else None),
            "spec_collective_time_source": "executed count times measured NCCL alpha; accounting estimate, not CPU or device collective latency",
            "spec_acceptance_rate": accepted / report["verified_tokens"] if report["verified_tokens"] else None,
            "spec_tokens_per_step": committed_count / len(steps),
            "spec_verify_len_hist": verify_hist, "spec_steps": fanout, "spec_by_k": by_k,
            "spec_expert_token_pairs": sum(s["expert_token_pairs"] for s in fanout),
            "spec_wasted_expert_token_pairs": sum(s["wasted_expert_token_pairs"] for s in fanout),
            "spec_unique_experts": [s["unique_experts_by_layer"] for s in fanout],
            "spec_decode_ms": decode_ms, "spec_ms_per_accepted_token": decode_ms / accepted if accepted and decode_ms is not None else None,
            "spec_ms_per_committed_token": decode_ms / committed_count if decode_ms is not None else None,
            "spec_collectives_per_step": sum(collective_counts) / len(steps),
            "spec_collective_ms_per_step": collective_ms / len(steps),
            "spec_collective_ms_per_accepted_token": collective_ms / accepted if accepted else None,
            "spec_ids_equal_base": True}


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    from superinfer.mpk.builders import weights

    alpha = alpha_report(args.alpha_report)
    observations = read_json(args.observations) if args.observations else None
    cpu = observations is not None and observations.get("runtime") == "cpu"
    default_protocol = sc.Protocol(**observations["protocol"]) if cpu else sc.DRY_PROTOCOL if args.dry_run else sc.PROTOCOL
    protocol = replace(default_protocol,
                       **{key: getattr(args, key) for key in ("prompt", "out", "warmup", "reps")
                          if getattr(args, key) is not None})
    require(protocol.prompt > 0 and protocol.out > 1 and protocol.reps > 0 and protocol.warmup >= 0,
            "protocol requires positive prompt and reps with out at least two and nonnegative warmup")
    protocol = replace(protocol, first_ids=min(protocol.first_ids, protocol.out))
    cut = sc.release_cut(8, protocol)
    config = weights.release_index().config["text_config"]
    topk, experts = config["num_experts_per_tok"], config["n_routed_experts"]
    if observations is not None:
        require(observations["protocol"] == asdict(protocol), "observation protocol differs from the requested protocol")
        if cpu:
            require(observations["engine"] == sc.ENGINE and observations["dtype"] == "bf16" and
                    observations["weights"] in ("bf16", "w4a8") and observations["measured_on"] == "cpu",
                    "CPU observations must identify their actual operands and runtime")
            config = observations["config"]
            topk, experts = config["num_experts_per_tok"], config["n_routed_experts"]
            require(integer(topk, 1) and integer(experts, topk) and integer(config["num_hidden_layers"], 1),
                    "invalid CPU model routing dimensions")
        else:
            require(observations["engine"] == sc.ENGINE and observations["runtime"] == "mirage" and
                    observations["dtype"] == "bf16" and observations["weights"] == cut["weights"] and
                    observations["measured_on"] == "device", "observations must identify the actual mpk/mirage W4A8 device run")
        require(len(observations["layouts"]) == len(args.layout), "observations omit or duplicate a requested layout")
    reports = []
    for world in args.layout:
        if args.dry_run:
            if world == 8:
                base, reason, refused = sc.dry_run_cut(protocol, world)
            else:
                base, reason, refused = sc.dry_run(protocol, world=world)
            require(base is not None and reason is None, reason or "base CPU rehearsal produced no report")
            report = dict(base)
            report["base"] = dict(base)
            report["base_refusal"] = refused
            modes = [empty_spec(mode, k) for mode, k in POLICIES]
        else:
            require(observations is not None,
                    "MPK DSpark execution and its device step log are unavailable here; use --dry-run or --observations FILE")
            layout = next(row for row in observations["layouts"] if row["world"] == world)
            require(len(layout["modes"]) == len(POLICIES), "observations must contain every fixed and variable policy")
            modes = [reduce_mode(next(row for row in layout["modes"] if row["mode"] == mode and row["draft_tokens"] == k),
                                 protocol, world, mode, k, topk, experts, config["num_hidden_layers"], alpha["alpha_us"], 0 if world == 1 else cut["collectives"][0], cpu=cpu)
                     for mode, k in POLICIES]
            report = {key: observations[key] for key in ("engine", "runtime", "dtype", "weights", "measured_on")}
            report.update({"protocol": asdict(protocol), "world": world, "cut": sc.LAYOUTS[world],
                           "base": None, "device_fields": list(sc.DEVICE_FIELDS), "commit": sc._commit(),
                           "measurement_scope": observations.get("measurement_scope", "device"),
                           "duration_ms_note": observations.get("duration_ms_note"),
                           "checkpoint_sha256": observations.get("checkpoint_sha256")})
        report.update({"alpha_us": alpha["alpha_us"], "alpha_measurement": alpha,
                       "spec_method": "dspark", "draft_tokens": VARIABLE_CAP, "spec_fixed_k": list(FIXED_K),
                       "spec_variable_cap": VARIABLE_CAP,
                       "spec_fixed": modes[:-1], "spec_confidence": modes[-1],
                       "spec_release_collectives_per_token": 0 if world == 1 else cut["collectives"][0],
                       "spec_release_collective_ms_per_token": (0 if world == 1 else cut["collectives"][0]) * alpha["alpha_us"] / 1000,
                       "spec_topk": topk, "spec_experts": experts, "spec_dry_run": args.dry_run})
        report["spec_observations"] = None if args.dry_run else {
            "source": str(args.observations), "sha256": hashlib.sha256(args.observations.read_bytes()).hexdigest()}
        reports.append(report)
    return reports


def check_plan(path: Path, reports: list[dict[str, Any]]) -> list[str]:
    """The device plan (dspark_executor --device --dry-run --plan) against this bench's own release cut."""
    plan = read_json(path)
    require(plan["engine"] == sc.ENGINE and plan["runtime"] == "mirage" and plan["measured_on"] == "plan",
            "the plan file is not a dspark_executor device plan")
    lines = []
    for report in reports:
        row = next((r for r in plan["layouts"] if r["world"] == report["world"]), None)
        if row is None:
            continue
        require(set(row["steps"]) == {f"{m}:{k}" for m, k in POLICIES}, f"plan for {report['world']} card(s) omits a policy")
        require(row["target_collectives"] == report["spec_release_collectives_per_token"],
                f"plan target collectives {row['target_collectives']} differ from the release cut's "
                f"{report['spec_release_collectives_per_token']} on {report['world']} card(s)")
        per_step = {step["collectives"] for step in row["steps"].values()}
        require(per_step == {row["draft_collectives"] + row["target_collectives"]}, "plan collectives per step are not draft + target")
        step = row["steps"]["spec_fixed:1"]
        ms = (row["draft_collectives"] + row["target_collectives"]) * report["alpha_us"] / 1000
        lines.append(f"PLAN {report['world']} card{'s' if report['world'] > 1 else ''}: {step['collectives']} collectives/step = "
                     f"{row['draft_collectives']} draft + {row['target_collectives']} target (release cut agrees), "
                     f"{step['draft_tasks_per_rank']} draft + {step['target_tasks_per_rank']} target tasks/rank, "
                     f"{ms:.5f} ms collectives/step at measured alpha (estimate)")
    require(bool(lines), "the plan shares no layout with this run")
    return lines


def display(value: Any) -> str:
    return "n/a" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dry-run", action="store_true", help="real base CPU runs; DSpark device measurements stay n/a")
    source.add_argument("--observations", type=Path, help="CPU or device verification steps (docs/bench-dspark.md)")
    parser.add_argument("--layout", type=int, choices=(1, 8), action="append", help="repeat for both (default: the observation file's layouts, else 1 and 8)")
    parser.add_argument("--alpha-report", type=Path, default=ALPHA_REPORT)
    parser.add_argument("--plan", type=Path, help="with --dry-run: check the device plan of dspark_executor --device --dry-run --plan")
    parser.add_argument("--report", type=Path, required=True, help="write one single_card REPORT JSONL row per layout")
    for flag in ("prompt", "out", "warmup", "reps"):
        parser.add_argument(f"--{flag}", type=int)
    try:
        args = parser.parse_args(argv)
        if not args.layout and args.observations:  # a recorded file names its own layouts; LAYOUTS grew a 4
            args.layout = [row["world"] for row in read_json(args.observations)["layouts"]]
        args.layout = args.layout or list(LAYOUTS)
        require(len(set(args.layout)) == len(args.layout), "duplicate layout requested")
        require(args.plan is None or args.dry_run, "--plan goes with --dry-run")
        reports = run(args)
        plan_lines = check_plan(args.plan, reports) if args.plan else []
        with args.report.open("w") as stream:
            for report in reports:
                line = json.dumps(report, allow_nan=False)
                stream.write(line + "\n")
                print(f"REPORT {line}")
        print("policy | " + " | ".join(f"{r['world']} card{'s' if r['world'] > 1 else ''}" for r in reports))
        for i, (mode, k) in enumerate(POLICIES):
            fields = []
            for report in reports:
                spec = (report["spec_fixed"] + [report["spec_confidence"]])[i]
                fields.append(", ".join(f"{key}={display(spec[key])}" for key in
                                        ("accepted_tokens_per_step", "spec_acceptance_rate", "spec_expert_token_pairs",
                                         "spec_wasted_expert_token_pairs", "spec_unique_experts", "spec_decode_ms",
                                         "spec_ms_per_accepted_token", "spec_collectives_per_step", "spec_collective_ms_per_step")))
            print(f"{mode} k={k} | " + " | ".join(fields))
        if any(r.get("duration_ms_note") for r in reports):
            print(reports[0]["duration_ms_note"])
        if args.dry_run:
            print(f"n/a: DSpark observations require this on-card step: {ON_CARD}")
        for line in plan_lines:
            print(line)
        first = reports[0]
        layouts = "; ".join(f"{r['world']} card{'s' if r['world'] > 1 else ''} {r['cut'] or 'unsharded'}: "
                            f"{r['spec_release_collectives_per_token']} base collectives/token, "
                            f"{r['spec_release_collective_ms_per_token']:.5f} ms at measured alpha" for r in reports)
        values = "; ".join(f"{r['world']} cards accepted/step=" +
                           "/".join(display(s["accepted_tokens_per_step"]) for s in r["spec_fixed"] + [r["spec_confidence"]])
                           for r in reports)
        if args.dry_run:
            values += "; " + "; ".join(f"{r['world']} cards base CPU ITL_p50={r['base']['itl_p50_ms']} ms" for r in reports)
        print(f"DSPARK-BENCH: PASS {first['engine']}/{first['runtime']} {first['dtype']} activations, "
              f"{first['weights']} weights, fixed k={','.join(map(str, FIXED_K))} and variable cap={VARIABLE_CAP} "
              f"(measured-curve confidence policy), {'CPU rehearsal' if args.dry_run else 'recorded CPU verification steps' if first['runtime'] == 'cpu' else 'recorded device steps'}, "
              f"alpha_us={first['alpha_us']} read from report JSON, {values}, {layouts}")
        return 0
    except Exception as exc:
        reason = " ".join(str(exc).split()) or type(exc).__name__
        print(f"DSPARK-BENCH: FAIL {reason}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
