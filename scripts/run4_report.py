"""RUN4-REPORT: a node run's status table from its pulled logs, in one command.

    python scripts/run4_report.py <pulled dir>... [--vs <an earlier run's pulled dir>...]

Searches every directory given (the node-run3 run directory, the node-dspark-* runs it holds, REF_HOME/runs'
accept-* directories, a collect tarball unpacked anywhere below) and prints:
  steps         summary.tsv of the newest node-run3 run: the counts, then every step that did not PASS;
  step(R)       ms per pass at R = 1 (the dspark step's non-speculative base) and R = k + 1 (each node-dspark-*
                result.json, dspark and dspark-k, not prefill-skip's): ITL x tau, the time per decoded id times the
                ids per pass; the least-squares slope (ms per row) and intercept over them (labelled two-point, and
                a step off it "2pt", when only two R exist, e.g. R = 1 and 6); one curve per prompt
                set (the six, and the coding-agent sessions agent-*, whose contexts differ), split by prompt name;
  tok/s per k   per prompt set (accept-<stamp> the six, accept-agent-<stamp> the agent sessions, accept-all-<stamp>
                both, split by name like the DSpark runs (run 5's ACCEPT_SET=all, DSPARK_PROMPTS=all)), whether every prompt ends in <｜Assistant｜><think> (a tau without it is stale),
                tau at k = 1 .. the block (node_reference.py tau on its accept.json), step(k + 1) measured or else off
                the fit, tok/s = 1000 tau / step, the step that 700 tok/s needs, and MPK's own tau and tok/s at k;
  R1 ITL        every bench step's BENCH-eight-W4A8 line (ITL p50 / p95, decode tok/s, TTFT) with its MoE layout and
                allreduce from the step's COMMAND, against the --vs run's bench;
  prefill-skip  the PREFILL-SKIP-AB verdict: ids and histograms identical, TTFT off -> on, the 8-row plan's TTFT and
                ITL when it ran;
  ref-engram    the REFERENCE-CHECK ... engram: verdict and ENGRAM-HASH-CHECK.
An item with nothing to read prints `absent` and what it looked for. The last line is
`RUN4-REPORT: <n> of 6 items read[; absent: ...]`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATION = (128804, 128821)  # <｜Assistant｜><think>, single_card.GENERATION
TP_DEFAULT = "91bcae83"  # the merge that made TP-in-expert the default MoE layout; before it, whole experts (ep)
STEP_LOG = re.compile(r"^\d+-([a-z0-9-]+)\.log$")
ACCEPT_DIR = re.compile(r"^accept(?:-(agent|all))?-\d{8}T\d{6}Z$")
BENCH = re.compile(r"^BENCH-eight-W4A8: (PASS|FAIL) (.*)")
ITL = re.compile(r"itl p50 ([0-9.]+) / p95 ([0-9.]+) ms, ([0-9.]+) tok/s decode")
TTFT = re.compile(r"ttft ([0-9.]+) ms")
TAU = re.compile(r"^DSPARK-ACCEPT: k=(\d+) tau=([0-9.]+)")
ENGRAM = re.compile(r"^REFERENCE-CHECK[^:]* engram: ")


def newest(paths: list[Path]) -> list[Path]:
    """By the directory's name (its UTC stamp), the newest last; a run pulled twice counts once."""
    seen = {}
    for p in sorted(paths, key=lambda p: (p.parent.name, len(str(p)))):
        seen[(p.parent.name, p.name)] = p
    return sorted(seen.values(), key=lambda p: p.parent.name)


def lines(path: Path) -> list[str]:
    return path.read_text(errors="replace").splitlines() if path.is_file() else []


def last(path: Path | None, pattern: re.Pattern[str]) -> str | None:
    found = [x for x in lines(path) if pattern.search(x)] if path else []
    return found[-1] if found else None


class Pull:
    """The files of the pulled directories that the report reads."""

    def __init__(self, dirs: list[Path]) -> None:
        files = [p for d in dirs for p in d.rglob("*") if p.is_file()]
        self.summaries = newest([p for p in files if p.name == "summary.tsv"])
        self.steps: dict[str, Path] = {}  # step name -> its log, the newest run's
        for p in newest([p for p in files if STEP_LOG.match(p.name) and p.parent.name.startswith("node-run3-")]):
            self.steps[STEP_LOG.match(p.name)[1]] = p
        self.results = [
            p
            for p in newest([p for p in files if p.name == "result.json"])
            if "node-dspark-" in str(p) and not any(x.startswith("prefill-skip") for x in p.parts)
        ]
        self.accepts = newest([p for p in files if p.name == "accept.json" and ACCEPT_DIR.match(p.parent.name)])

    def summary(self) -> tuple[Path, list[list[str]]] | None:
        if not self.summaries:
            return None
        path = self.summaries[-1]
        return path, [row.split("\t") for row in lines(path)[1:] if row]

    def status(self, step: str) -> str:
        """The step's summary row, ` (step <STATUS>: <verdict>)` when it did not PASS."""
        row = next((r for r in (self.summary() or (None, []))[1] if r[0] == step and len(r) > 4), None)
        return f" (step {row[1]}: {row[4][:120]})" if row and row[1] != "PASS" else ""

    def command(self, step: str) -> str:
        head = lines(self.steps[step])[:1] if step in self.steps else []
        return head[0] if head and head[0].startswith("COMMAND: ") else ""


def run_sha(path: Path) -> str:
    m = next((re.search(r"-([0-9a-f]{7,40})$", p) for p in path.parts if p.startswith("node-run3-")), None)
    return m[1] if m else ""


def layout(pull: Pull, step: str) -> str:
    command = pull.command(step)
    tags = [
        t
        for flag, t in (
            ("MPK_MOE_LAYOUT=ep", "ep"),
            ("MPK_MOE_LAYOUT=tp", "tp"),
            ("W4A8_DIAG_LOCAL_ALLREDUCE=1", "DIAG local allreduce"),
            ("MPK_ALLREDUCE_TILE_COLS=512", "tile 512"),
        )
        if flag in command
    ]
    if not any(t in ("ep", "tp") for t in tags):
        sha = run_sha(pull.steps[step])
        known = sha and subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", sha], capture_output=True).returncode == 0
        if known:
            tp = (
                subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", TP_DEFAULT, sha], capture_output=True).returncode
                == 0
            )
            tags.insert(0, f"{'tp' if tp else 'ep'} (the default at {sha})")
        else:
            tags.insert(0, f"the default layout at {sha or 'an unknown commit'}")
    oneshot = "MPK_ALLREDUCE=oneshot" in command
    return ", ".join(tags + (["oneshot"] if oneshot else []))


def steps(pull: Pull) -> list[str]:
    got = pull.summary()
    if got is None:
        return []
    path, rows = got
    counts = {s: sum(r[1] == s for r in rows if len(r) > 1) for s in ("PASS", "FAIL", "TIMEOUT", "SKIP")}
    out = [f"steps         {', '.join(f'{n} {s}' for s, n in counts.items())} of {len(rows)}; {path}"]
    out += [f"  {r[1]:<8} {r[0]:<16} {r[4][:200] if len(r) > 4 else ''}" for r in rows if len(r) > 1 and r[1] != "PASS"]
    return out


SETS = {"six": lambda name: not name.startswith("agent-"), "agent": lambda name: name.startswith("agent-")}


def step_r(pull: Pull) -> dict[int, dict]:
    """R -> the newest result.json at R: k, base, its timed runs (one per prompt) and its path."""
    out = {}
    for path in pull.results:
        r = json.loads(path.read_text())
        timed = [x for x in r["runs"] if x.get("itl_ms") is not None and x["decoded"] > 0 and x["decode_passes"] > 0]
        if timed:
            out[1 if r.get("base") else r["k"] + 1] = {"k": r["k"], "base": bool(r.get("base")), "runs": timed, "src": path}
    return out


def curves(points: dict[int, dict]) -> dict[str, dict[int, dict]]:
    """Per prompt set (the six, agent-*), R -> step ms (ITL x ids per pass), tau and ITL over that set's prompts:
    the context differs between the sets, so each has its own step(R)."""
    out: dict[str, dict[int, dict]] = {}
    for name, keep in SETS.items():
        for rows, p in points.items():
            runs = [x for x in p["runs"] if keep(x["name"])]
            decoded = sum(x["decoded"] for x in runs)
            if not runs:
                continue
            itl = sum(x["itl_ms"] * x["decoded"] for x in runs) / decoded
            tau = 1.0 if p["base"] else decoded / sum(x["decode_passes"] for x in runs)
            out.setdefault(name, {})[rows] = {**p, "step": itl * tau, "tau": tau, "itl": itl, "prompts": len(runs)}
    return out


def fit(points: dict[int, dict]) -> tuple[float, float] | None:
    if len(points) < 2:
        return None
    xs, ys = list(points), [p["step"] for p in points.values()]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)
    return slope, my - slope * mx


def step_lines(sets: dict[str, dict[int, dict]]) -> list[str]:
    out = []
    for name, points in sets.items():
        each = " | ".join(
            f"R={r} {p['step']:.3f} ms" + (" (base)" if p["base"] else f" (k={p['k']} tau {p['tau']:.2f})")
            for r, p in sorted(points.items())
        )
        out.append(f"step(R) {name:<5} {each}; {next(iter(points.values()))['prompts']} prompts")
        line = fit(points)
        if line:
            lo, hi = min(points), max(points)
            ratio = f", step({hi})/step({lo}) {points[hi]['step'] / points[lo]['step']:.2f}" if lo != hi else ""
            two = f" (two-point: a straight line through R={lo} and R={hi}, no point between to test it)"
            over = two if len(points) == 2 else f" over {len(points)} points"
            out.append(f"  slope {line[0]:.3f} ms/row, intercept {line[1]:.3f} ms{over}{ratio}")
    srcs = {r: p["src"] for points in sets.values() for r, p in points.items()}
    return out + [f"  R={r}: {src}" for r, src in sorted(srcs.items())]


def accept_tau(path: Path, keep: Callable[[str], bool]) -> dict[int, float]:
    """tau at k = 1 .. the block by node_reference.py tau, on the accept.json prompts that `keep` names."""
    r = json.loads(path.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        part = Path(tmp) / "accept.json"
        part.write_text(json.dumps({**r, "prompts": [x for x in r["prompts"] if keep(x["name"])]}))
        done = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/node_reference.py"),
                "tau",
                "--result",
                str(part),
                "--k",
                *map(str, range(1, r["block"] + 1)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    return {int(m[1]): float(m[2]) for m in map(TAU.match, done.stdout.splitlines()) if m}


def think(path: Path, keep: Callable[[str], bool]) -> str:
    prompts = [p for p in json.loads(path.read_text()) if keep(p["name"])] if path.is_file() else []
    bad = [p["name"] for p in prompts if tuple(p["ids"][-2:]) != GENERATION]
    if not prompts:
        return "THINK unknown (no prompts.json)"
    return f"THINK FAIL ({', '.join(bad)} without <think>: a stale tau)" if bad else f"THINK PASS {len(prompts)} prompts"


def tokps(pull: Pull, sets: dict[str, dict[int, dict]]) -> list[str]:
    """One table per prompt set: accept-<stamp> is the six, accept-agent-<stamp> the agent sessions, and
    accept-all-<stamp> both, split by name (agent-*)."""
    tables: dict[str, Path] = {}
    for path in pull.accepts:
        kind = ACCEPT_DIR.match(path.parent.name)[1]
        for name in SETS if kind == "all" else [kind or "six"]:
            tables[name] = path
    out = []
    for name, path in tables.items():
        taus = accept_tau(path, SETS[name])
        if not taus:
            continue
        points = sets.get(name, {})
        line = fit(points)
        out.append(f"tok/s {name:<7} {think(path.parent / 'prompts.json', SETS[name])}; {path}")
        out.append("   k  tau    step(k+1) ms     tok/s   700 needs  | MPK tau   itl ms  tok/s")
        for k, tau in sorted(taus.items()):
            p = points.get(k + 1)
            fitted = "2pt" if len(points) == 2 else "fit"  # two points: the line is assumed, not tested
            step, how = (p["step"], "meas") if p else ((line[0] * (k + 1) + line[1]), fitted) if line else (None, "")
            rate = f"{1000 * tau / step:7.1f}" if step else "      -"
            mpk = f"{p['tau']:.2f}    {p['itl']:6.3f}  {1000 / p['itl']:6.1f}" if p else "-"
            shown = f"{step:7.3f} {how:<4}" if step else "      -     "
            out.append(f"  {k:>2}  {tau:.2f}  {shown}    {rate}   {1000 * tau / 700:6.2f} ms  | {mpk}")
        if not points:
            out.append(f"  no MPK DSpark run on the {name} prompts")
    return out


def benches(pull: Pull) -> list[tuple[str, str, re.Match[str] | None, str]]:
    """(step, layout, the ITL match, the line) of every bench step with a BENCH-eight-W4A8 line."""
    out = []
    for step, path in sorted(pull.steps.items()):
        line = last(path, BENCH) if step.startswith("bench") else None
        if line:
            out.append((step, layout(pull, step), ITL.search(line), line))
    return out


def r1_itl(pull: Pull, vs: Pull | None, sets: dict[str, dict[int, dict]]) -> list[str]:
    was = {s: m for s, _, m, _ in benches(vs)} if vs else {}
    old = was.get("bench")
    out = []
    for step, how, m, line in benches(pull):
        verdict = BENCH.match(line)[1]
        if not m:
            out.append(f"R1 ITL        {step} ({how}): {verdict} {BENCH.match(line)[2][:160]}")
            continue
        ttft = TTFT.search(line)
        delta = ""
        if old and step == "bench":
            d = float(m[1]) - float(old[1])
            delta = f"; vs the earlier run's bench {old[1]} ms: {d:+.3f} ms ({100 * d / float(old[1]):+.1f}%)"
        out.append(
            f"R1 ITL        {step} ({how}): {verdict} p50 {m[1]} / p95 {m[2]} ms, {m[3]} tok/s, "
            f"TTFT {ttft[1] if ttft else '?'} ms{delta}{pull.status(step)}"
        )
    if out and vs and old is None:
        out.append("  the --vs dirs hold no bench step's BENCH-eight-W4A8 line")
    base = [f"{name} {points[1]['itl']:.3f} ms" for name, points in sets.items() if 1 in points]
    if out and base:
        out.append(f"  R=1 DSpark base (non-speculative step graph): ITL {', '.join(base)}")
    return out


def prefill(pull: Pull) -> list[str]:
    line = last(pull.steps.get("prefill-skip"), re.compile(r"^PREFILL-SKIP-AB: (PASS|FAIL|SKIP)"))
    if line is None:
        row = next((r for r in (pull.summary() or (None, []))[1] if r[0] == "prefill-skip" and len(r) > 4), None)
        return [f"prefill-skip  {row[1]}: {row[4][:200]}"] if row else []
    rows = re.search(r"rows 8: TTFT median ([0-9.]+) -> ([0-9.]+) ms, ITL median ([0-9.]+) -> ([0-9.]+) ms( \([^)]*\))?", line)
    ttft = re.search(r"TTFT median ([0-9.]+) -> ([0-9.]+) ms", line)
    out = [f"prefill-skip  {line.split(': ', 1)[1].split(';')[0]}"]
    if ttft:
        out.append(f"  skip: TTFT median {ttft[1]} -> {ttft[2]} ms")
    if rows:
        out.append(f"  8-row prefill: TTFT median {rows[1]} -> {rows[2]} ms, ITL median {rows[3]} -> {rows[4]} ms{rows[5] or ''}")
    return out + [f"  {pull.steps['prefill-skip']}"]


def engram(pull: Pull) -> list[str]:
    for step in ["ref-engram", *sorted(pull.steps)]:
        line = last(pull.steps.get(step), ENGRAM)
        if line:
            hashed = last(pull.steps[step], re.compile(r"^ENGRAM-HASH-CHECK: "))
            return [f"ref-engram    {line}"] + ([f"  {hashed}"] if hashed else []) + [f"  {pull.steps[step]}"]
    row = next((r for r in (pull.summary() or (None, []))[1] if r[0] == "ref-engram" and len(r) > 4), None)
    return [f"ref-engram    {row[1]}: {row[4][:200]}"] if row else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", type=Path, nargs="+", help="the pulled directories")
    ap.add_argument("--vs", type=Path, nargs="+", help="an earlier run's pulled directories, for the R1 ITL")
    a = ap.parse_args(argv)
    missing = [str(d) for d in a.dirs + (a.vs or []) if not d.is_dir()]
    if missing:
        print(f"RUN4-REPORT: FAIL not a directory: {', '.join(missing)}")
        return 1
    pull, vs = Pull(a.dirs), Pull(a.vs) if a.vs else None
    sets = curves(step_r(pull))
    items = {
        "steps": (steps(pull), "no summary.tsv"),
        "step(R)": (step_lines(sets), "no node-dspark-*/result.json or base/result.json"),
        "tok/s per k": (tokps(pull, sets), "no accept-*/accept.json"),
        "R1 ITL": (r1_itl(pull, vs, sets), "no bench step log with a BENCH-eight-W4A8 line"),
        "prefill-skip": (prefill(pull), "no prefill-skip step log or summary row"),
        "ref-engram": (engram(pull), "no REFERENCE-CHECK ... engram: line or ref-engram summary row"),
    }
    print(f"RUN4-REPORT {' '.join(map(str, a.dirs))}" + (f" vs {' '.join(map(str, a.vs))}" if a.vs else ""))
    for name, (out, why) in items.items():
        print("\n".join(out) if out else f"{name:<13} absent: {why}")
    absent = [name for name, (out, _) in items.items() if not out]
    print(f"RUN4-REPORT: {len(items) - len(absent)} of {len(items)} items read" + (f"; absent: {', '.join(absent)}" if absent else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
