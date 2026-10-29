"""CPU black-box run-7 plan/parser, report and staged-reference routing checks; no node/GPU."""

import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def invoke(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        cwd=ROOT,
        env=dict(os.environ, PY=sys.executable, PYTHON=sys.executable, **(env or {})),
        text=True,
        capture_output=True,
        timeout=60,
    )


def main() -> None:
    count = 0
    full = invoke("bash", "scripts/node-run3.sh", "--verify")
    assert full.returncode == 0, full.stdout + full.stderr
    plan = json.loads(full.stdout)
    names = [r["name"] for r in plan["steps"]]
    assert names.index("setup") < names.index("stage") < names.index("engram-probe") < names.index("top2-base")
    assert (
        names.index("top2-compare")
        < names.index("agent-k4")
        < names.index("code-k4")
        < names.index("mixed-k4")
        < names.index("skip-0-1")
        < names.index("ref-engram")
        < names.index("kernel-table")
    )
    assert plan["step_minutes"] == sum(r["estimate_min"] for r in plan["steps"]) == 225
    assert plan["total_minutes"] == 240 and plan["estimated_cost_usd"] == 68
    assert plan["execution"].startswith("PLAN ONLY") and all(r["pull"] and r["cap_min"] >= r["estimate_min"] for r in plan["steps"])
    assert "--target-top2" in next(r["command"] for r in plan["steps"] if r["name"] == "top2-base")
    assert all(
        "--target-top2" not in r["command"]
        for r in plan["steps"]
        if r["name"] in {f"{s}-k{k}" for s in ("agent", "code", "mixed") for k in (4, 5)}
    )
    assert [r["name"] for r in plan["steps"] if "--accept-window" in r["command"]] == ["top2-k5"]
    diagnostic = next(r for r in plan["steps"] if r["name"] == "top2-k5")
    analysis = next(r for r in plan["steps"] if r["name"] == "top2-compare")
    assert (diagnostic["estimate_min"], diagnostic["cap_min"]) == (15, 25)
    assert (analysis["estimate_min"], analysis["cap_min"]) == (1, 2)
    assert "scripts/accept-window-compare.py" in analysis["command"] and "RUN6_ACCEPT:?" in analysis["command"]
    skip = next(r for r in plan["steps"] if r["name"] == "skip-compare")
    assert skip["command"].count("scripts/prefill_skip_ab.py") == 4
    assert skip["command"].index("scripts/run7-draft-rows.py") > skip["command"].rindex("scripts/prefill_skip_ab.py")
    assert "RUN6_K5_RESULT:?" in skip["command"] and "RUN6_PROMPTS:?" in skip["command"]
    assert (skip["estimate_min"], skip["cap_min"]) == (1, 2)
    for row in plan["steps"]:
        check = invoke("bash", "-n", "-c", row["command"])
        assert check.returncode == 0, (row["name"], check.stderr)
    count += 1
    short = invoke("bash", "scripts/node-run3.sh", "--verify", "--budget", "3h")
    assert short.returncode == 0, short.stderr
    p = json.loads(short.stdout)
    assert p["step_minutes"] == 170 and p["total_minutes"] == 180 and p["estimated_cost_usd"] == 51
    assert set(p["dropped"]) == {"ref-engram", "kernel-table"}
    count += 1
    one = invoke("bash", "scripts/node-run3.sh", "--verify", "--step", "code-k5", "topo")
    assert one.returncode == 0 and [r["name"] for r in json.loads(one.stdout)["steps"]] == ["topo", "code-k5"]
    count += 1
    for args in (("--step", "wat"), ("--step", "setup", "setup"), ("--budget", "0"), ("--execute",)):
        done = invoke("bash", "scripts/node-run3.sh", "--verify", *args)
        assert done.returncode != 0, args
        count += 1
    with tempfile.TemporaryDirectory(prefix="run7-check-") as tmp:
        tmp = Path(tmp)
        (tmp / "prompts").mkdir()
        for group in ("agent", "code", "mixed"):
            (tmp / "prompts" / f"{group}.json").write_text(
                json.dumps([{"name": "one", "ids": [128804, 128821]}, {"name": "two", "ids": [1, 128804, 128821]}])
            )
            for k in (4, 5):
                dest = tmp / f"{group}-k{k}"
                dest.mkdir()
                result = dict(
                    base=False,
                    k=k,
                    world=4,
                    ranks_agree=True,
                    runs=[
                        dict(name="one", prompt=2, ids=[1, 2, 3, 4], decoded=4, decode_passes=2, itl_ms=5),
                        dict(name="two", prompt=3, ids=[5, 6, 7], decoded=3, decode_passes=1, itl_ms=10),
                    ],
                )
                (dest / "result.json").write_text(json.dumps(result))
        done = invoke(sys.executable, "-I", "scripts/node-run7.py", "report", "--run", str(tmp))
        assert done.returncode == 0, done.stdout + done.stderr
        rows = json.loads(done.stdout.split(": ", 1)[1])["rows"]
        assert len(rows) == 6 and all(r["tau"] == 7 / 3 and r["tok_s"] == 140 for r in rows)
        count += 1
        path = tmp / "agent-k4/result.json"
        good = json.loads(path.read_text())
        for bad in ("missing", "trace", "ranks", "timing", "role"):
            value = copy.deepcopy(good)
            if bad == "missing":
                value["runs"] = []
            elif bad == "trace":
                value["target_top2_diagnostic"] = {}
            elif bad == "ranks":
                value["ranks_agree"] = False
            elif bad == "timing":
                value["runs"][0]["itl_ms"] = float("nan")
            else:
                value["base"] = True
            path.write_text(json.dumps(value))
            done = invoke(sys.executable, "-I", "scripts/node-run7.py", "report", "--run", str(tmp))
            assert done.returncode == 1 and "RUN7-REPORT: FAIL" in done.stderr, (bad, done.stdout, done.stderr)
            count += 1
        source, staged = tmp / "source", tmp / "staged"
        source.mkdir()
        staged.mkdir()
        config = dict(engram_layer_ids=[1, 14], engram_num_embeddings=[4, 4], engram_head_dim=32)
        for directory in (source, staged):
            (directory / "config.json").write_text(json.dumps(config))
            (directory / "tokenizer.json").write_text("{}")
        header = json.dumps({"layers.1.engram.embed.weight": dict(dtype="BF16", shape=[4, 32], data_offsets=[0, 256])}).encode()
        (staged / "engram-tables.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(256))
        env = dict(REL=str(source), REF_ENGRAM_TABLE_DIR=str(staged))
        done = invoke("bash", "scripts/node-reference-check.sh", "--engram", "--paths-only", env=env)
        assert done.returncode == 0, done.stdout + done.stderr
        paths = json.loads(next(x.split(": ", 1)[1] for x in done.stdout.splitlines() if x.startswith("REFERENCE-PATHS: ")))
        assert paths == dict(convert_source=str(source), tokenizer_source=str(source), mpk_source=str(staged))
        count += 1
        for bad in ("no-dir", "no-engram", "bad-table"):
            badenv = dict(env)
            args = ["--engram", "--paths-only"]
            if bad == "no-dir":
                badenv["REF_ENGRAM_TABLE_DIR"] = str(tmp / "absent")
            elif bad == "no-engram":
                args = ["--paths-only"]
            else:
                (staged / "engram-tables.safetensors").unlink()
            done = invoke("bash", "scripts/node-reference-check.sh", *args, env=badenv)
            assert done.returncode != 0 and "REFERENCE-PATHS:" not in done.stdout, (bad, done.stdout, done.stderr)
            count += 1
        wrapper = tmp / "wrapper"
        (wrapper / "scripts/model").mkdir(parents=True)
        (wrapper / "scripts/mirage-native-patches").mkdir()
        native = wrapper / "superinfer/mpk/adapters/mirage/runtime/_native"
        native.mkdir(parents=True)
        (native / ".superinfer-patches").write_text("series " + hashlib.sha256(b"").hexdigest() + "\n0001-fixture.patch\n")
        (wrapper / "scripts/node-run7-kernel-table.sh").write_text((ROOT / "scripts/node-run7-kernel-table.sh").read_text())
        (wrapper / "scripts/node-env.sh").write_text(': "${PY:?}" "${TMPDIR:?}"\n')
        (wrapper / "scripts/model/graphs.sh").write_text('mkdir -p "$1"\n')
        (wrapper / "scripts/model/graph_only.py").write_text('print("GRAPH-ONLY fixture")\n')
        runner = wrapper / "superinfer/mpk/adapters/mirage/h200_kernel_table.py"
        runner.write_text('import json,os,sys\nwith open(os.environ["ACTION_LOG"], "a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n')
        evidence = tmp / "kernel-evidence"
        evidence.mkdir()
        pull = tmp / "pull.log"
        env = dict(
            RUN=str(evidence),
            CUDA_HOME="/fixture/cuda",
            TMPDIR=str(tmp),
            ACTION_LOG=str(tmp / "actions.jsonl"),
            RUN7_PULL_COMMAND='printf "%s\\n" "$RUN7_PULL_PHASE" >> "$PULL_LOG"',
            PULL_LOG=str(pull),
        )
        done = invoke("bash", str(wrapper / "scripts/node-run7-kernel-table.sh"), env=env)
        assert done.returncode == 0 and "RUN7-KERNEL-TABLE: PASS" in done.stdout, done.stdout + done.stderr
        actions = [json.loads(line) for line in (tmp / "actions.jsonl").read_text().splitlines()]
        assert len(actions) == 16 and len(pull.read_text().splitlines()) == 4
        assert [a[a.index("--mode") + 1] for a in actions if "--prepare" in a] == ["grid", "draft-r4-grid", "whole", "unsplit"]
        count += 1
        # Existing evidence must not be overwritten, even with a valid stamp.
        done = invoke("bash", str(wrapper / "scripts/node-run7-kernel-table.sh"), env=env)
        assert done.returncode != 0 and len((tmp / "actions.jsonl").read_text().splitlines()) == 16
        count += 1
    print(f"RUN7-CHECK: PASS {count} black-box cases; CPU/synthetic only")


if __name__ == "__main__":
    main()
