"""Run-7 plan and CPU input/report helpers. The plan prints commands; it NEVER executes them."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

MIXED = ["prose", "code", "math", "json", "chat-en", "chat-zh", "agent-edit-hints", "agent-edit-rename", "agent-fnmatch", "agent-shlex"]
CODE = {
    "code-lru": "Implement a Python LRUCache with get and put in O(1), a fixed positive capacity, and tests for eviction and updates.",
    "code-intervals": "Write a Python function merge_intervals(intervals) for unsorted closed intervals. Do not mutate input. Include tests for empty input, containment, and touching endpoints.",
    "code-jsonl": "Write a Python iterator that reads UTF-8 JSONL from a file, skips blank lines, and reports malformed JSON with its line number. Include tests and resource cleanup.",
    "code-toposort": "Implement deterministic topological sorting in Python for a directed graph. Include isolated nodes, detect cycles, and test both acyclic and cyclic examples.",
}
LAUNCH = '"$PY" -m superinfer.mpk.adapters.mirage.dspark_launch --world 4 --rank-cache "$CACHE" --release "$REL" --out 256'
SELF = '"$PY" scripts/node-run7.py'


def steps() -> list[dict]:
    rows = []

    def add(name: str, estimate: int, cap: int, command: str, pull: str, question: str, requires: tuple | list = ()) -> None:
        rows.append(
            dict(name=name, estimate_min=estimate, cap_min=cap, command=command, pull=pull, question=question, requires=list(requires))
        )

    add("topo", 1, 2, "WORLD=4 bash scripts/node-topo.sh", "topo.log, nvidia-smi topo -m", "full four-GPU fabric")
    add(
        "setup",
        45,
        70,
        "NODE_SETUP_MIN=70 NODE_SETUP_MAX_MIN=70 bash scripts/node-run.sh four --setup-only",
        "setup.log, SOURCE_REVISION, preflight, source-completeness evidence",
        "complete pinned source before conversion",
        ["topo"],
    )
    add(
        "stage",
        3,
        8,
        f'{SELF} stage --source "$REL" --staged "$SHM"',
        "stage.log, staged config and source identity (not the 101GB table)",
        "Engram writable mapped inputs",
        ["setup"],
    )
    add(
        "engram-probe",
        2,
        3,
        '"$PY" -m superinfer.mpk.adapters.mirage.engram_node_probe --staged "$SHM" --devices 0 1 2 3',
        "engram-probe.log and all probe artifacts named there",
        "Q2: mapped-table device access",
        ["stage"],
    )
    add(
        "selftest",
        2,
        5,
        'WORLD=4 SELFTEST_DIR="$RUN/selftest" bash scripts/nvshmem-selftest.sh',
        "$RUN/selftest, selftest.log",
        "P2P atomics before MPI megakernel",
        ["setup"],
    )
    add(
        "rank-cache",
        5,
        15,
        'W4A8_LOCAL_DIR="$REL" bash scripts/bench-eight-w4a8.sh --fetch-only --world 4 --model "$RANK_CACHE"',
        "rank-cache.log, cache manifests; set CACHE to exact directory containing rank-0..3",
        "TP4 cache identity",
        ["setup"],
    )
    add(
        "prompts",
        1,
        3,
        f'{SELF} prompts --source "$REL" --out "$RUN/prompts"',
        "$RUN/prompts (all IDs, texts and hashes)",
        "frozen agent, code-generation, mixed-ten sets",
        ["setup"],
    )
    for base in (True, False):
        name = "top2-base" if base else "top2-k5"
        extra = "--base" if base else '--accept-window --baseline "$RUN/top2-base/result.json"'
        add(
            name,
            10 if base else 15,
            25,
            f'{LAUNCH} --k 5 --target-top2 {extra} --prompts "$RUN/prompts/mixed.json" --logs "$RUN/{name}"',
            f"$RUN/{name}, {name}.log, exit status (pull BEFORE next launch)",
            "Q1: first-divergence target margins",
            ["selftest", "rank-cache", "prompts", *([] if base else ["top2-base"])],
        )
    add(
        "top2-compare",
        1,
        2,
        '"$PY" -I scripts/dspark-top2-compare.py --base "$RUN/top2-base/result.json" '
        '--verify "$RUN/top2-k5/result.json" --base-prompts "$RUN/prompts/mixed.json" --verify-prompts "$RUN/prompts/mixed.json" &&\n'
        '"$PY" -I scripts/accept-window-compare.py --result "$RUN/top2-k5/result.json" '
        '--reference "${RUN6_ACCEPT:?retained reference accept.json required}" '
        '--prompts "$RUN/prompts/mixed.json" --reference-prompts "${RUN6_PROMPTS:?retained reference prompts required}" '
        '> "$RUN/agent-window-comparison.log"',
        "top2-compare.log, agent-window-comparison.log",
        "Q1: first divergence and matched-horizon diagnostic tau; neither is an exact-ID PASS",
        ["top2-base", "top2-k5"],
    )
    for group in ("agent", "code", "mixed"):
        for k in (4, 5):
            name = f"{group}-k{k}"
            add(
                name,
                8,
                20,
                f'DSPARK_PROMPTS={group} {LAUNCH} --k {k} --prompts "$RUN/prompts/{group}.json" --logs "$RUN/{name}"',
                f"$RUN/{name}, {name}.log, frozen prompts; pull after EACH k",
                f"headline {group}: untraced decode tau and tok/s, not a correctness verdict",
                ["selftest", "rank-cache", "prompts"],
            )
    add(
        "coding-report",
        1,
        2,
        f'{SELF} report --run "$RUN"',
        "coding-report.log (per-set and per-prompt rows)",
        "coding headline; mixed-ten only a secondary comparison",
        [f"{g}-k{k}" for g in ("agent", "code", "mixed") for k in (4, 5)],
    )
    for mode, repeat in ((0, 1), (1, 1), (1, 2), (0, 2)):
        name = f"skip-{mode}-{repeat}"
        add(
            name,
            8,
            20,
            f'MPK_PREFILL_SKIP={mode} {LAUNCH} --k 5 --prompts "$RUN/prompts/mixed.json" --logs "$RUN/{name}"',
            f"$RUN/{name}, {name}.log",
            "Q3: fixed R6 prefill ABBA; same-mode IDs AND histograms",
            ["selftest", "rank-cache", "prompts"],
        )
    checks = []
    for left, right in (("0-1", "0-2"), ("1-1", "1-2"), ("0-1", "1-1"), ("0-2", "1-2")):
        checks.append(f'"$PY" scripts/prefill_skip_ab.py --off "$RUN/skip-{left}" --on "$RUN/skip-{right}"')
    checks.append(
        '"$PY" -I scripts/run7-draft-rows.py --run "$RUN" '
        '--baseline "${RUN6_K5_RESULT:?retained run6 k5 result required}" '
        '--baseline-prompts "${RUN6_PROMPTS:?retained run6 prompts required}" '
        '> "$RUN/draft-rows-comparison.log"'
    )
    add(
        "skip-compare",
        1,
        2,
        " &&\n".join(checks),
        "skip-compare.log, draft-rows-comparison.log; all four comparisons must pass",
        "Q3: exact repeat controls, then historical count-derived tau change (not isolated fix effect)",
        [f"skip-{m}-{r}" for m in (0, 1) for r in (1, 2)],
    )
    add(
        "ref-engram",
        25,
        40,
        'W4A8_DROP_ENGRAM=0 REF_ENGRAM_TABLE_DIR="$SHM" bash scripts/node-reference-check.sh --engram --agent agent-fnmatch',
        "$REF_HOME/runs/L2-*-engram-*, conversion source stamp, all rank logs",
        "Q2: end-to-end L2 Engram reference correctness after sampled probe",
        ["engram-probe", "selftest", "rank-cache"],
    )
    add(
        "kernel-table",
        30,
        45,
        "bash scripts/node-run7-kernel-table.sh",
        "$RUN/kernel-table after EACH mode, graphs, logs and binaries",
        "H200 per-kind prices; synthetic overlap routes, not whole-model predictions",
        ["setup"],
    )
    add(
        "collect",
        3,
        10,
        'WS="$MODEL_DIR" SRC="$PWD" bash scripts/node-collect.sh final',
        "final archive plus entire RUN; verify desktop copy before destruction",
        "retain evidence even after a failed phase",
    )
    return rows


def plan(args: argparse.Namespace) -> dict:
    rows = steps()
    if args.step:
        known = {r["name"] for r in rows}
        if len(set(args.step)) != len(args.step) or set(args.step) - known:
            raise ValueError("duplicate/unknown step; selection is in priority order, not argument order")
        rows = [r for r in rows if r["name"] in args.step]
    if args.budget == "3h":
        dropped = [r["name"] for r in rows if r["name"] in ("kernel-table", "ref-engram")]
        rows = [r for r in rows if r["name"] not in dropped]
        reserve = 10
    else:
        dropped, reserve = [], 15
    elapsed = 0
    for row in rows:
        elapsed += row["estimate_min"]
        row["estimated_end_min"] = elapsed
    return {
        "kind": "PLANNING ESTIMATE, not H200 measured runtime",
        "execution": "PLAN ONLY; no commands executed",
        "steps": rows,
        "dropped": dropped,
        "step_minutes": elapsed,
        "reserve_minutes": reserve,
        "total_minutes": elapsed + reserve,
        "rate_usd_per_hour": 17,
        "estimated_cost_usd": round((elapsed + reserve) * 17 / 60, 2),
        "blockers": [
            "merged step-tree containment and GPU/port idle guards (si-engram follow-up4)",
            "complete pinned 48/48 source validation before conversion/reuse (follow-up5)",
            "0060 live-draft-row fix and series-matched native core",
            "merged H200 kernel-table runner for selected table step",
        ],
        "policy": "Every step needs owned-session cleanup on all exits, rc+verdict checks, and a verified pull. Dependencies are NOT auto-added. Never run this JSON as a blind shell pipeline.",
    }


def prompts(args: argparse.Namespace) -> None:
    # Project dependency imports are deliberate, in a source script rather than a downloaded directory.
    from tokenizers import Tokenizer

    args.out.mkdir(parents=True, exist_ok=False)
    candidates = args.out / "candidates.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("node_reference.py")),
            "prompts",
            "--set",
            "all",
            "--max-ids",
            "4096",
            "--tokenizer",
            str(args.source / "tokenizer.json"),
            "--to",
            str(candidates),
        ],
        check=True,
    )
    data = json.loads(candidates.read_text())
    indexed = {p["name"]: p for p in data}
    if len(indexed) != len(data) or not set(MIXED) <= indexed.keys():
        raise ValueError("historical ten missing/duplicated; do not silently shrink the set")
    agent = [p for p in data if p["name"].startswith("agent-")]
    tok = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    cfg = json.loads((args.source / "tokenizer_config.json").read_text())
    bos = cfg["bos_token"]
    bos = bos["content"] if isinstance(bos, dict) else bos
    special = [tok.token_to_id(t) for t in (bos, "<｜User｜>", "<｜Assistant｜>", "<think>")]
    if any(t is None for t in special) or special[-2:] != [128804, 128821]:
        raise ValueError("unexpected release tokenizer generation IDs")
    code = [
        {"name": name, "text": text, "ids": special[:2] + tok.encode(text, add_special_tokens=False).ids + special[-2:]}
        for name, text in CODE.items()
    ]
    sets = {"agent": agent, "code": code, "mixed": [indexed[n] for n in MIXED]}
    for name, items in sets.items():
        if not items or any(not p["ids"] or len(p["ids"]) > 4096 or p["ids"][-2:] != special[-2:] for p in items):
            raise ValueError(f"invalid {name} prompt set")
        (args.out / f"{name}.json").write_text(json.dumps(items) + "\n")
    manifest = {
        name: {
            "count": len(items),
            "names": [p["name"] for p in items],
            "sha256": hashlib.sha256((args.out / f"{name}.json").read_bytes()).hexdigest(),
        }
        for name, items in sets.items()
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("RUN7-PROMPTS: PASS " + json.dumps(manifest, sort_keys=True))


def report(args: argparse.Namespace) -> None:
    rows = []
    for group in ("agent", "code", "mixed"):
        expected = json.loads((args.run / "prompts" / f"{group}.json").read_text())
        names = {p["name"]: p["ids"] for p in expected}
        if not names or len(names) != len(expected):
            raise ValueError("empty/duplicate prompt set")
        for k in (4, 5):
            path = args.run / f"{group}-k{k}" / "result.json"
            result = json.loads(path.read_text())
            if (
                result["base"] is not False
                or result["k"] != k
                or result["world"] != 4
                or result["ranks_agree"] is not True
                or "target_top2_diagnostic" in result
            ):
                raise ValueError(f"{path}: wrong mode, diagnostic timing, or rank disagreement")
            runs = result["runs"]
            if len(runs) != len(names) or {r["name"] for r in runs} != set(names):
                raise ValueError(f"{path}: missing/duplicate/unexpected prompts")
            tokens, passes, milliseconds = 0, 0, 0.0
            per_prompt = []
            for r in runs:
                n, p, itl = r["decoded"], r["decode_passes"], r["itl_ms"]
                if (
                    type(n) is not int
                    or type(p) is not int
                    or p <= 0
                    or n <= 0
                    or len(r["ids"]) != n
                    or r["prompt"] != len(names[r["name"]])
                    or not 1 <= n / p <= k + 1
                    or type(itl) not in (int, float)
                    or not math.isfinite(itl)
                    or itl <= 0
                ):
                    raise ValueError(f"{path}: invalid decode timing/counts")
                tokens += n
                passes += p
                milliseconds += n * itl
                per_prompt.append(dict(name=r["name"], tau=n / p, tok_s=1000 / itl, decoded=n))
            rows.append(
                dict(
                    set=group,
                    k=k,
                    tau=tokens / passes,
                    tok_s=1000 * tokens / milliseconds,
                    decoded=tokens,
                    decode_passes=passes,
                    per_prompt=per_prompt,
                    result=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    print(
        "RUN7-REPORT: "
        + json.dumps({"scope": "MEASURED input decode timing; excludes TTFT/load/compile; not correctness", "rows": rows}, sort_keys=True)
    )


def filtered_config(source: Path, layers: int) -> dict:
    cfg = json.loads((source / "config.json").read_text())
    c = cfg.get("text_config", cfg)
    pairs = [(layer, rows) for layer, rows in zip(c["engram_layer_ids"], c["engram_num_embeddings"], strict=True) if layer < layers]
    if not pairs:
        raise ValueError("no selected Engram layers")
    c["engram_layer_ids"], c["engram_num_embeddings"] = map(list, zip(*pairs, strict=True))
    return cfg


def tables(args: argparse.Namespace) -> None:
    # Called before reference setup/conversion: explicit malformed staging never falls back to REL.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from superinfer.mpk.adapters.mirage.engram_host import map_host_tables

    if args.source.resolve() == args.staged.resolve():
        raise ValueError("table-only directory must differ from complete source")
    for name in ("config.json", "tokenizer.json", "engram-tables.safetensors"):
        if not (args.staged / name).is_file():
            raise ValueError(f"missing staged {name}")
    if (args.staged / "model.safetensors.index.json").exists():
        raise ValueError("staged directory must not contain the source shard index")
    cfg = filtered_config(args.source, args.layers)
    if filtered_config(args.staged, args.layers) != cfg:
        raise ValueError("staged/source config differs")
    if (args.source / "tokenizer.json").read_bytes() != (args.staged / "tokenizer.json").read_bytes():
        raise ValueError("staged/source tokenizer differs")
    map_host_tables(args.staged, cfg, register=False)
    print(f"RUN7-TABLES: PASS source={args.source} mpk_tables={args.staged} layers={args.layers}")


def stage(args: argparse.Namespace) -> None:
    import shutil

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from superinfer.mpk.adapters.mirage.engram_host import stage_host_tables, table_bytes

    cfg = filtered_config(args.source, 2)
    if cfg.get("text_config", cfg)["engram_layer_ids"] != [1]:
        raise ValueError("run7 stages exactly layer 1")
    if args.staged.exists() or args.source.resolve() == args.staged.resolve():
        raise ValueError("staging requires a fresh, distinct directory; never overwrite mapped files")
    parent = args.staged.parent.resolve()
    fs = subprocess.run(["findmnt", "-n", "-o", "FSTYPE", "-T", str(parent)], check=True, text=True, capture_output=True).stdout.strip()
    if fs != "tmpfs":
        raise ValueError("staging destination must be verified tmpfs")
    # Conservative capacity, not a complete capability/source-identity preflight.
    needed = sum(t.stored for t in table_bytes(cfg, weights="w4a8")) + 1024**2
    headroom = 320 * 1024**3
    available = (
        int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))) * 1024
    )
    cg = next(line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    root = Path("/sys/fs/cgroup") / cg.lstrip("/")
    current = int((root / "memory.current").read_text())
    maximum = (root / "memory.max").read_text().strip()
    room = available if maximum == "max" else min(available, int(maximum) - current)
    if shutil.disk_usage(parent).free < needed or room < needed + headroom:
        raise ValueError(f"insufficient tmpfs/RAM/cgroup headroom: table={needed}, available={room}, reserve={headroom}")
    args.staged.mkdir()
    stage_host_tables(args.source, args.staged, cfg)
    shutil.copyfile(args.source / "tokenizer.json", args.staged / "tokenizer.json")
    args.layers = 2
    tables(args)
    print("RUN7-STAGE: PASS selected L2 tables; no device capability proof")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--step", nargs="+")
    p.add_argument("--budget", choices=("full", "3h"), default="full")
    for action in ("prompts", "stage", "tables"):
        p = sub.add_parser(action)
        p.add_argument("--source", type=Path, required=True)
        p.add_argument("--out" if action == "prompts" else "--staged", type=Path, required=True)
        if action == "tables":
            p.add_argument("--layers", type=int, required=True)
    p = sub.add_parser("report")
    p.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "plan":
            print(json.dumps(plan(args), indent=2))
        else:
            {"prompts": prompts, "report": report, "stage": stage, "tables": tables}[args.action](args)
        return 0
    except (OSError, ValueError, KeyError, TypeError, StopIteration, subprocess.CalledProcessError) as exc:
        print(f"RUN7-{args.action.upper()}: FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
