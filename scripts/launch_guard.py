"""Launch guards for the stages of docs/reports/launch-readiness.md. CPU only; nothing here queries a device.

    python -m scripts.launch_guard envelope STAGE                 # minutes, dollars and abort points of a stage
    python -m scripts.launch_guard credit STAGE [--balance USD]   # refuse to start below 1.25 x the envelope
    python -m scripts.launch_guard deadline STAGE [--start EPOCH] # the wall-clock times at which to abort
    python -m scripts.launch_guard convert SRC                    # is a conversion needed at all? (header-only)
    python -m scripts.launch_guard evidence STAGE RUNDIR          # the one line that turns a stage green

Every row prints `OK <name>: ...` or `FAIL <name>: ...`; exit 0 only when every row is OK.
STAGE is one of single, single-real, four, eight, dspark.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESERVE = 1.25  # the balance must cover the envelope and a quarter more: the last 8-card run ended at $0 mid-run


@dataclass(frozen=True)
class Stage:
    cards: int
    usd_per_hour: float
    rate_source: str
    phases: tuple[tuple[str, int], ...]  # (what, cap in minutes), in order; the run is killed at each cap
    aborts: tuple[tuple[int, str], ...]  # (minute after boot, the condition that must hold by then or the node goes)
    blocked: str = ""  # non-empty: no command exists that turns this stage green on a device; no money may be spent

    @property
    def minutes(self) -> int:
        return sum(m for _, m in self.phases)

    @property
    def dollars(self) -> float:
        return round(self.minutes * self.usd_per_hour / 60, 2)


STAGES = {
    "single": Stage(
        1, 3.4967, "vast.ai 1xH200, docs/cost-ledger.md row 1a",
        (("boot, node-bootstrap.sh to NODE-PREFLIGHT: PASS", 30), ("bench-w4a8.sh --layout single (W4A8_CAP_MIN)", 90),
         ("copy lab/runs off, node-clean-check.sh, destroy", 10)),
        ((30, "NODE-PREFLIGHT: PASS printed"), (80, "[MPK INIT] Total tasks: 17998 in console.txt (warmup alone is 2,022 s; later cannot finish)"),
         (120, "a BENCH-W4A8 verdict line"), (130, "instance destroyed"))),
    "single-real": Stage(
        1, 3.4967, "vast.ai 1xH200, docs/cost-ledger.md row 1a",
        (("boot, node-bootstrap.sh", 30),
         ("bench-eight-w4a8.sh --fetch-only --copy --rank 0, by byte range (64,776,101,632 B)", 15),
         ("single_card load-only --rank 0 onto one card, console.txt", 30), ("teardown", 10)),
        ((30, "NODE-PREFLIGHT: PASS printed"), (45, "FETCH rank 0 after: N/N B"), (75, "a LOAD-ONLY verdict line"),
         (85, "instance destroyed"))),
    "eight": Stage(
        8, 48.95, "8xH200 NV18, docs/reports/eight-card-node-recipe.md (9,410 s = $128)",
        (("boot, node-bootstrap.sh --eight, with the 476 GB download in parallel", 30),
         ("bench-eight-w4a8.sh, W4A8_LOCAL_DIR linked, LAUNCH_CAP_MIN", 90),
         ("copy lab/runs off, node-clean-check.sh, destroy", 10)),
        ((30, "NODE-PREFLIGHT: PASS and the snapshot complete (48 shards, 510,286,023,000 B)"),
         (35, "OK plan: world=8 weights=w4a8 collectives/token=[81]*8 and LINK rank 0..7"),
         (75, "[MPK INIT] in all eight rank-*.stdout (100 warmups must fit before T+120)"), (120, "a BENCH-eight-W4A8 verdict line"),
         (130, "instance destroyed"))),
    "four": Stage(
        4, 23.93, "vast.ai 4xH200 offer 45686955 at $23.93/h, HANDOFF-superinfer.md section 11 (not yet rented)",
        (("boot, node-bootstrap.sh, with the 476 GB download in parallel", 30),
         ("bench-eight-w4a8.sh --world 4, W4A8_LOCAL_DIR linked, LAUNCH_CAP_MIN", 90),
         ("copy lab/runs off, node-clean-check.sh, destroy", 10)),
        ((30, "NODE-PREFLIGHT: PASS and the snapshot complete (48 shards, 510,286,023,000 B)"),
         (120, "a BENCH-eight-W4A8 verdict line"), (130, "instance destroyed"))),
    "dspark": Stage(
        8, 48.95, "the eight-card rate; DSpark runs inside the eight-card engine",
        (("none: no device executor", 0),), (),
        blocked="DSpark has a CPU executor and a reducer of recorded steps (docs/bench-dspark.md); no command "
                "produces device verification steps"),
}


def row(name: str, ok: bool, detail: str) -> bool:
    print(f"{'OK' if ok else 'FAIL'} {name}: {detail}", flush=True)
    return ok


def envelope(stage: str) -> int:
    s = STAGES[stage]
    print(f"ENVELOPE {stage}: {s.cards} card(s) at ${s.usd_per_hour}/h ({s.rate_source})")
    for what, minutes in s.phases:
        print(f"  {minutes:>3} min  {what}")
    print(f"  {s.minutes:>3} min  = ${s.dollars:.2f}; start only with a balance >= ${s.dollars * RESERVE:.2f}")
    for minute, condition in s.aborts:
        print(f"  abort at T+{minute} min unless: {condition}")
    if s.blocked:
        print(f"  BLOCKED: {s.blocked}")
    return 0


def balance_usd(given: float | None) -> tuple[float | None, str]:
    if given is not None:
        return given, "--balance"
    if os.environ.get("LAUNCH_BALANCE_USD"):
        return float(os.environ["LAUNCH_BALANCE_USD"]), "LAUNCH_BALANCE_USD"
    try:  # UNTESTED: never called from the desktop (no rental account use without credit)
        out = subprocess.run(["vastai", "show", "user", "--raw"], capture_output=True, text=True, timeout=60)
        return float(json.loads(out.stdout)["credit"]), "vastai show user --raw"
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        return None, f"no balance: pass --balance or LAUNCH_BALANCE_USD ({type(exc).__name__})"


def credit(stage: str, given: float | None) -> int:
    s = STAGES[stage]
    need = round(s.dollars * RESERVE, 2)
    ok = row("stage", not s.blocked, s.blocked or f"{stage} has a device command")
    have, source = balance_usd(given)
    if have is None or not math.isfinite(have):
        ok &= row("balance", False, source)
    else:
        ok &= row("balance", have >= need,
                  f"${have:.2f} from {source}; need ${need:.2f} = {RESERVE} x ${s.dollars:.2f} ({s.minutes} min)")
    print(f"CREDIT-GUARD {stage}: {'PASS' if ok else 'REFUSED'}")
    return 0 if ok else 1


def deadline(stage: str, start: float) -> int:
    s = STAGES[stage]
    stamp = lambda minute: time.strftime("%H:%M:%S", time.localtime(start + 60 * minute))  # noqa: E731
    print(f"DEADLINES {stage}: boot at {stamp(0)}")
    for minute, condition in s.aborts:
        print(f"  {stamp(minute)}  (T+{minute})  abort unless: {condition}")
    print(f"  {stamp(s.minutes)}  (T+{s.minutes})  hard stop: destroy the instance, whatever is running")
    return 0


def convert_needed(src: Path) -> int:
    from superinfer.mpk.builders import convert, weights

    if src.name == "release":
        tensors = {n: (t.dtype, t.shape) for n, t in weights.release_index().tensors.items()}
        what = "the pinned release index (superinfer/mpk/builders/weights.release_index)"
    elif src.is_file():
        manifest = json.loads(src.read_text())
        tensors, what = None, f"manifest {src}"
    elif any(src.glob("*.safetensors.json")):
        tensors, what = convert.read_headers(src), f"header cache {src}"
    else:
        tensors = {n: (s.dtype, s.shape) for n, s in convert.read_sources(src).items()}
        what = f"checkpoint headers in {src} (no payload read)"
    if tensors is not None:
        manifest = convert.dry_run(tensors)
    lossy = [g["group"] for g in manifest["groups"] if not g["lossless"]]
    ok = row("convert", not lossy,
             f"{manifest['tensors_out']} tensors, {len(manifest['groups'])} groups, {manifest['bytes_out']} B from "
             f"{what}; " + ("0 requantised: already W4A8, do not run convert-w4a8.py (a byte copy)" if not lossy else
                            f"{len(lossy)} group(s) need requantisation ({', '.join(lossy[:3])}): convert on the "
                            "desktop and upload the result; never convert on a rented node"))
    return 0 if ok else 1


# --- evidence ------------------------------------------------------------------------------------------------------
TAGS = {"single": ("SMOKE-W4A8", "BENCH-W4A8"), "four": ("BENCH-eight-W4A8",), "eight": ("BENCH-eight-W4A8",)}
RECOMPUTED = ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s")


def evidence(stage: str, run: Path) -> int:
    from superinfer.mpk.adapters.mirage import single_card as sc

    s = STAGES[stage]
    if s.blocked:
        row("stage", False, s.blocked)
        print(f"LAUNCH-EVIDENCE {stage}: NOT GREEN")
        return 1
    ok = True
    console = run / "console.txt"
    lines = console.read_text().splitlines() if console.is_file() else []
    last = lines[-1] if lines else ""
    if stage == "single-real":  # load-only writes no REPORT: its verdict line carries the measured numbers
        ok &= row("verdict", last.startswith("LOAD-ONLY: PASS rank 0: ") and "H200" in last and "measured HBM" in last,
                  f"last line of console.txt: {last[:160]!r}")
        print(f"LAUNCH-EVIDENCE {stage}: {'GREEN ' + last.removeprefix('LOAD-ONLY: PASS ') if ok else 'NOT GREEN'}")
        return 0 if ok else 1
    ok &= row("verdict", any(last.startswith(f"{t}: PASS ") for t in TAGS[stage]) and "dry-run" not in last.lower(),
              f"last line of console.txt: {last[:160]!r}")
    diag = next((line for line in lines if line.startswith("DIAG ")), None)  # W4A8_DIAG_*, diagnostic.py
    ok &= row("faithful", diag is None, f"{diag}: a diagnostic configuration is never evidence" if diag else
              "no DIAG line: the release configuration")
    reports = (run / "report.jsonl").read_text().splitlines() if (run / "report.jsonl").is_file() else []
    if not reports:
        row("report", False, f"no report.jsonl lines in {run}")
        print(f"LAUNCH-EVIDENCE {stage}: NOT GREEN")
        return 1
    r = json.loads(reports[-1])
    protocol = sc.asdict(sc.PROTOCOL)
    world = {"four": 4, "eight": 8}.get(stage, 1)
    # a stale verdict: the bench line names the layout its numbers are from (ffb0643), and the numbers are this report's
    layout = f"[layout {(world, world, world)}]"
    ttft = re.search(r"\bttft (\S+) ms", last)
    try:
        same_run = ttft is not None and float(ttft.group(1)) == float(r.get("ttft_ms"))
    except (TypeError, ValueError):
        same_run = False
    stale = [why for bad, why in (
        (last.startswith("BENCH-W4A8: ") and layout not in last, f"no {layout} in the BENCH-W4A8 line"),
        (not same_run, f"the line's ttft {ttft.group(1) if ttft else 'none'} ms is not report.jsonl's "
                       f"{r.get('ttft_ms')} ms")) if bad]
    ok &= row("layout", not stale, "; ".join(stale) + ": console.txt is from another layout or run" if stale else
              f"the verdict carries this report's numbers{f' and {layout}' if last.startswith('BENCH-W4A8: ') else ''}")
    ok &= row("commit", sc._known_commit(r.get("commit")), f"commit {r.get('commit')!r}")
    ok &= row("protocol", r.get("protocol") == protocol, f"{r.get('protocol')} vs PROTOCOL {protocol}")
    ok &= row("device", r.get("measured_on") == "device" and "H200" in str(r.get("device")),
              f"measured_on {r.get('measured_on')!r}, device {r.get('device')!r}")
    ok &= row("engine", (r.get("runtime"), r.get("weights"), r.get("world")) == ("mirage", "w4a8", world),
              f"runtime {r.get('runtime')!r}, weights {r.get('weights')!r}, world {r.get('world')!r}")
    ok &= row("determinism", r.get("deterministic") is True and r.get("out_lengths") == [protocol["out"]] * protocol["reps"],
              f"deterministic {r.get('deterministic')}, out_lengths {r.get('out_lengths')}, drift {r.get('drift')}")
    ok &= row("memory", isinstance(r.get("peak_hbm_bytes"), int), f"peak_hbm_bytes {r.get('peak_hbm_bytes')}")
    timelines = r.get("timelines_s")
    if not timelines or len(timelines) != r["protocol"]["reps"]:
        ok &= row("re-derive", False, "no timelines_s: the numbers cannot be recomputed from this log")
    else:
        ran = sc.Protocol(**r["protocol"])  # recompute under the protocol the run used; the protocol row judges it
        got = sc.report_metrics([sc.stats(t, ran.prompt, ran.out) for t in timelines], ran)
        diff = {k: (r.get(k), got[k]) for k in RECOMPUTED if r.get(k) != got[k]}
        ok &= row("re-derive", not diff, f"{', '.join(RECOMPUTED)} recomputed from timelines_s"
                  + (f"; differ (reported, recomputed): {diff}" if diff else ": equal"))
    if stage == "eight":
        ok &= row("collectives", r.get("collectives_per_token") == 81, f"{r.get('collectives_per_token')} per token")
    if world > 1:
        ranks = r.get("rank_metrics") or []
        ok &= row("ranks", len(ranks) == world, f"{len(ranks)} rank_metrics")
        stdout = [run / f"rank-{i}.stdout" for i in range(world)]
        ok &= row("rank logs", all(p.is_file() and not p.read_text().startswith("UNMEASURED") for p in stdout),
                  f"rank-0..{world - 1}.stdout written by the launched ranks")
        topo = run / "topology.txt"
        ok &= row("topology", topo.is_file() and "UNMEASURED" not in topo.read_text(), "nvidia-smi topo -m captured")
    verdict = "GREEN" if ok else "NOT GREEN"
    print(f"LAUNCH-EVIDENCE {stage}: {verdict}" + (
        f" commit={r['commit']} decode={r['decode_tok_s']} tok/s itl_p50={r['itl_p50_ms']} ms "
        f"ttft={r['ttft_ms']} ms peak_hbm={r['peak_hbm_bytes']} B deterministic=true" if ok else ""))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m scripts.launch_guard", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("envelope", "credit", "deadline", "evidence"):
        q = sub.add_parser(name)
        q.add_argument("stage", choices=STAGES)
        if name == "credit":
            q.add_argument("--balance", type=float)
        if name == "deadline":
            q.add_argument("--start", type=float, default=None, help="epoch seconds of the boot [now]")
        if name == "evidence":
            q.add_argument("run", type=Path)
    q = sub.add_parser("convert")
    q.add_argument("src", type=Path, help="a checkpoint dir, a header cache, a w4a8 manifest JSON, or 'release'")
    a = p.parse_args(argv)
    if a.cmd == "envelope":
        return envelope(a.stage)
    if a.cmd == "credit":
        return credit(a.stage, a.balance)
    if a.cmd == "deadline":
        return deadline(a.stage, time.time() if a.start is None else a.start)
    if a.cmd == "convert":
        return convert_needed(a.src)
    return evidence(a.stage, a.run)


if __name__ == "__main__":
    raise SystemExit(main())
