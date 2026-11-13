# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One boot, the three Artificial Analysis text workloads, one AA metric per cell.

Artificial Analysis measures 1K, 10K and 100K input workloads under a single-prompt and
a concurrent scenario. This driver makes the workload the cell and concurrency a
separate axis: every runnable workload is crossed with `aa.concurrency`, and the sweep's
per-run JSONs are reduced to AA metrics per request.

The numbers are only as trustworthy as the inputs:

- Output speed is output tokens (including reasoning) over the full request duration
  including TTFT. A request that fails on the endpoint's side (server error, 429 or
  timeout) counts as 0 tok/s and stays in N, which is AA's rule.
- Prompts come from the `aa-prompts-<workload>.jsonl` custom files, with no
  oversampling: a file must contain at least `num_prompts` unique prompts.
- Every cell names its serving configuration (`config=...`), and the driver refuses
  to read a result directory it did not create in this run (stale results are not
  MEASURED).
- A cell is `FAIL` when its result has fewer requests than `num_prompts x runs`, its
  endpoint error rate exceeds `max_error_rate`, or a successful request misses the fixed
  output length. Missing data is `NOT-AA`. Both make the run exit nonzero.

    python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /data/tmp/sweep
    python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /tmp/s --dry-run

`--dry-run` prints the exact commands and writes the parameter files; it touches no GPU.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import gzip
import hashlib
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import regex as re

REPO_ROOT = Path(__file__).resolve().parents[2]
PINS = REPO_ROOT / "superinfer/pins.yaml"
AA_WORKLOAD_IDS = ("1k", "10k", "100k", "vision")
AA_INPUT_TOLERANCE = 0.10
DEFAULT_COMMON = {
    "backend": "openai-chat",
    "endpoint": "/v1/chat/completions",
    "dataset_name": "custom",
    "ignore_eos": True,
    "metric_percentiles": "50,90,95,99",
    "no_oversample": True,
    "save_result": True,
    "save_detailed": True,
}
# Keys the driver uses to build a cell but that must never reach the bench CLI.
# `_benchmark_name` is the exception: `vllm bench sweep` consumes it to name the
# result directory. Anything else underscore-prefixed becomes a flag -- a cell
# carrying `_diagnostic: False` produced `--no--diagnostic` and every cell
# exited 2.
INTERNAL_KEYS = ("_workload", "_concurrency", "_diagnostic")
SWEEP_CONSUMED_KEYS = ("_benchmark_name",)
RUN_RE = re.compile(r"^run=(\d+)\.json$")
FAILURE_RE = re.compile(r"^run=(\d+)\.failure\.json$")
DRIVER_ENV = {
    "SUPERINFER_NOTIFY_WEBHOOK",
    "SUPERINFER_PRICE_PER_HOUR",
    "SUPERINFER_BUDGET_MIN",
    "SUPERINFER_RUN_STARTED_AT",
    "SUPERINFER_SKU",
}
RATE_LIMIT_RE = re.compile(
    r"(?i)too many requests|rate.?limit|http(?: error)?[ :=]*429|"
    r"status(?: code)?[ :=]*429|\b429\b\s*(?:too many|rate|retry)"
)
TIMEOUT_RE = re.compile(
    r"(?i)\b(?:TimeoutError|ReadTimeout|ConnectTimeout|ServerTimeoutError|"
    r"asyncio\.TimeoutError)\b|timed out"
)
HTTP_408_RE = re.compile(
    r"(?i)http(?: error)?[ :=]*408|status(?: code)?[ :=]*408|"
    r"\b408\b\s*request timeout"
)
HTTP_5XX_RE = re.compile(
    r"(?i)http(?: error)?[ :=]*5\d\d|status(?: code)?[ :=]*5\d\d|"
    r"\b5\d\d\b\s*(?:internal|server|bad gateway|service unavailable|"
    r"gateway timeout)|internal server error|bad gateway|service unavailable|"
    r"gateway timeout"
)
NETWORK_RE = re.compile(
    r"(?i)connection (?:reset|refused|aborted|closed)|broken pipe|incomplete read|"
    r"remote end closed|never received a valid chunk|server (?:error|disconnected)|"
    r"clientconnector|aiohttp|connect error|cannot connect"
)
HTTP_4XX_RE = re.compile(r"(?i)http(?: error)?[ :=]*4\d\d|status(?: code)?[ :=]*4\d\d")
ENDPOINT_KINDS = {"timeout", "http_408", "http_429", "http_5xx", "network"}
OVERLAY_CHECK = r"""
import hashlib
import importlib.metadata as metadata
import sys

import pybase64

paths = set(sys.argv[1:])
overlaid = False
dist = metadata.distribution("vllm")
for entry in dist.files or []:
    if str(entry) not in paths or not entry.hash:
        continue
    data = entry.locate().read_bytes()
    digest = pybase64.urlsafe_b64encode(
        hashlib.sha256(data).digest()
    ).rstrip(b"=").decode()
    if digest != entry.hash.value:
        overlaid = True
print("OVERLAY-INSTALLED", "true" if overlaid else "false")
"""
_SIGNAL = None
_ACTIVE_CHILD: subprocess.Popen | None = None
_SERVER_GROUPS: dict[int, str | None] = {}


def _fail(message: str) -> None:
    raise SystemExit(f"PLAN: FAIL {message}")


def _pin(name: str) -> str | None:
    if not PINS.exists():
        return None
    for line in PINS.read_text().splitlines():
        match = re.match(rf"^\s*{re.escape(name)}:\s*([^\s#]+)", line)
        if match:
            return match.group(1)
    return None


def _model_revision() -> str | None:
    if not PINS.exists():
        return None
    in_model = False
    for line in PINS.read_text().splitlines():
        if re.match(r"^\S", line):
            in_model = line.startswith("model:")
        elif in_model:
            match = re.match(r"^\s+revision:\s*([^\s#]+)", line)
            if match:
                return match.group(1)
    return None


def _git_short_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _overlay_revision() -> str | None:
    sha = _git_short_sha()
    if sha:
        return sha
    listing = REPO_ROOT / "superinfer/align/overlay.list"
    if listing.exists():
        match = re.match(r"^# rev (\S+)", listing.read_text().splitlines()[0])
        if match:
            return match.group(1)
    return None


# ---------------------------------------------------------------- plan
def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text())
    if "aa" not in plan and "bench" in plan:
        _fail(
            "legacy 'bench' cells are not AA workloads; move them under "
            "'aa.workloads' and give 'aa.concurrency' as a separate axis"
        )
    for key in ("budget_min", "serve", "aa", "extra", "serving"):
        if key not in plan:
            _fail(f"missing key {key!r} in {path}")
    aa = plan["aa"]
    for key in (
        "workloads",
        "concurrency",
        "single_concurrency",
        "parallel_concurrency",
        "parallel_workload",
    ):
        if key not in aa:
            _fail(f"missing aa.{key!r} in {path}")
    workloads = aa["workloads"]
    ids = [workload.get("id") for workload in workloads]
    if tuple(ids) != AA_WORKLOAD_IDS:
        _fail(f"workloads must be exactly {AA_WORKLOAD_IDS} in order, got {ids}")
    for workload in workloads:
        wid = workload["id"]
        for key in ("input_len", "output_len", "min_output", "definition"):
            if key not in workload:
                _fail(f"workload {wid} misses {key!r}")
        if workload["input_len"] < 1:
            _fail(f"workload {wid}: input_len must be positive")
        if workload["output_len"] < workload["min_output"]:
            _fail(
                f"workload {wid}: output_len={workload['output_len']} is below "
                f"the configured minimum {workload['min_output']} (ours, not AA)"
            )
        if workload.get("not_aa"):
            if not isinstance(workload["not_aa"], str):
                _fail(f"workload {wid}: not_aa must say why")
        elif "num_prompts" not in workload:
            _fail(f"workload {wid} misses 'num_prompts'")
    concurrency = aa["concurrency"]
    if not concurrency or any(
        not isinstance(level, int) or level < 1 for level in concurrency
    ):
        _fail("aa.concurrency must be a non-empty list of positive integers")
    if len(set(concurrency)) != len(concurrency):
        _fail(f"duplicate concurrency levels: {concurrency}")
    if aa["single_concurrency"] != 1:
        _fail("our single-request level is concurrency 1")
    if aa["parallel_concurrency"] != 10:
        _fail(
            "our requested parallel level is concurrency 10; AA does not publish "
            "its concurrent level"
        )
    for key in ("single_concurrency", "parallel_concurrency"):
        if aa[key] not in concurrency:
            _fail(f"aa.{key}={aa[key]} is not in aa.concurrency={concurrency}")
    headline = aa.get("headline_concurrency")
    if headline is not None:
        if (
            not headline
            or any(not isinstance(level, int) or level < 1 for level in headline)
            or len(set(headline)) != len(headline)
        ):
            _fail("aa.headline_concurrency must be a non-empty list of unique levels")
        missing = sorted(set(headline) - set(concurrency))
        if missing:
            _fail(f"aa.headline_concurrency levels {missing} are not in concurrency")
        for key in ("single_concurrency", "parallel_concurrency"):
            if aa[key] not in headline:
                _fail(
                    f"aa.headline_concurrency must include aa.{key}={aa[key]} "
                    "(the scorecard reports both)"
                )
    if aa["parallel_workload"] not in ids:
        _fail(f"parallel_workload {aa['parallel_workload']!r} is not a workload")
    runnable = [w for w in workloads if not w.get("not_aa")]
    by_id = {w["id"]: w for w in runnable}
    if aa["parallel_workload"] not in by_id:
        _fail("parallel_workload is marked NOT-AA, so the parallel scenario is lost")
    for workload in runnable:
        if workload["num_prompts"] < max(concurrency):
            _fail(
                f"workload {workload['id']}: num_prompts={workload['num_prompts']} "
                f"is below the largest concurrency {max(concurrency)}"
            )
    runs = plan.get("runs", 1)
    if not isinstance(runs, int) or runs < 1:
        _fail("runs must be a positive integer")
    timeout = plan.get("cell_timeout_min", 45)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        _fail("cell_timeout_min must be positive")
    extra_timeout = plan.get("extra_timeout_min", 60)
    if not isinstance(extra_timeout, (int, float)) or extra_timeout <= 0:
        _fail("extra_timeout_min must be positive")
    max_error_rate = plan.get("max_error_rate", 0.0)
    if not isinstance(max_error_rate, (int, float)) or not 0 <= max_error_rate <= 1:
        _fail("max_error_rate must be between 0 and 1")
    serving = plan["serving"]
    if serving.get("mode", "overlay") not in ("stock", "overlay"):
        _fail("serving.mode must be 'stock' or 'overlay'")
    for step in plan["extra"]:
        for key in ("name", "cmd"):
            if key not in step:
                _fail(f"extra step misses {key!r}: {step}")
        if "timeout_min" in step and (
            not isinstance(step["timeout_min"], (int, float))
            or step["timeout_min"] <= 0
        ):
            _fail(f"extra {step['name']}: timeout_min must be positive")
    sampling = plan.get("sampling")
    if not isinstance(sampling, dict):
        _fail("missing 'sampling' block (AA perf rule: temperature/top_p)")
    for key in ("temperature", "top_p"):
        if not isinstance(sampling.get(key), (int, float)):
            _fail(f"sampling.{key} must be numeric")
    backend = (plan.get("bench_common") or {}).get("backend", DEFAULT_COMMON["backend"])
    if backend not in ("openai-chat", "openai-completions"):
        _fail(
            "sampling needs an openai-compatible backend; vllm bench serve refuses "
            f"sampling flags with backend={backend!r}"
        )
    return plan


def bench_cells(plan: dict) -> tuple[list[dict], list[dict]]:
    """The workload x concurrency cells, plus the workloads that cannot be issued.

    Only `aa.headline_concurrency` cells feed the scorecard; other levels are
    diagnostics and do not fail the run.
    """
    aa = plan["aa"]
    headline = set(headline_concurrency(plan))
    cells: list[dict] = []
    skipped: list[dict] = []
    for workload in aa["workloads"]:
        if workload.get("not_aa"):
            skipped.append(workload)
            continue
        for concurrency in aa["concurrency"]:
            cells.append(
                {
                    "_benchmark_name": f"aa-{workload['id']}-c{concurrency}",
                    "max_concurrency": concurrency,
                    "num_prompts": workload["num_prompts"],
                    "_workload": workload,
                    "_concurrency": concurrency,
                    "_diagnostic": concurrency not in headline,
                }
            )
    return cells, skipped


def headline_concurrency(plan: dict) -> list[int]:
    """The concurrency levels the scorecard consumes (AA's own level is unknown)."""
    aa = plan["aa"]
    return list(
        aa.get("headline_concurrency")
        or [aa["single_concurrency"], aa["parallel_concurrency"]]
    )


def experiment_name(plan: dict) -> str:
    return str(plan.get("experiment", "aa-sweep"))


def experiment_dir(out: Path, plan: dict) -> Path:
    return out / "results" / experiment_name(plan)


# ---------------------------------------------------------------- prompts
def _prompt_base(plan: dict) -> Path:
    configured = Path(plan.get("prompt_dir", "tools/benchsuite/data"))
    return configured if configured.is_absolute() else REPO_ROOT / configured


def prompt_paths(plan: dict) -> dict[str, Path]:
    """The custom dataset each runnable workload will pass to vllm bench serve."""
    base = _prompt_base(plan)
    paths = {}
    for workload in plan["aa"]["workloads"]:
        if workload.get("not_aa"):
            continue
        name = workload.get("prompt_file") or f"aa-prompts-{workload['id']}.jsonl"
        paths[workload["id"]] = base / name
    return paths


def _read_prompts(path: Path) -> list[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return _prompt_rows(path, handle)
    with path.open(encoding="utf-8") as handle:
        return _prompt_rows(path, handle)


def _prompt_rows(path: Path, handle) -> list[str]:
    prompts = []
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"{path}: row without a non-empty 'prompt'")
        prompts.append(prompt)
    return prompts


def prepare_prompts(
    plan: dict, out: Path, dry_run: bool
) -> tuple[dict[str, Path], list[str], list[str]]:
    """Materialise prompt files and check uniqueness; missing files are dry-run only."""
    usable: dict[str, Path] = {}
    problems: list[str] = []
    missing: list[str] = []
    for workload in plan["aa"]["workloads"]:
        if workload.get("not_aa"):
            continue
        wid = workload["id"]
        source = prompt_paths(plan)[wid]
        gz = source.with_name(source.name + ".gz")
        if not source.exists() and gz.exists():
            source = gz
        if not source.exists():
            missing.append(wid)
            usable[wid] = source
            continue
        try:
            prompts = _read_prompts(source)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            problems.append(f"prompt file {source}: {exc}")
            usable[wid] = source
            continue
        unique = len(set(prompts))
        if unique < workload["num_prompts"]:
            problems.append(
                f"prompt file {source}: {unique} unique prompts, "
                f"num_prompts={workload['num_prompts']}"
            )
        target = source
        if source.suffix == ".gz":
            target = out / "prompts" / f"aa-prompts-{wid}.jsonl"
            with contextlib.suppress(OSError):
                target.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(source, "rt", encoding="utf-8") as src:
                target.write_text(src.read())
        usable[wid] = target
    return usable, problems, missing


def preflight_pandas(venv_py: str | None) -> str | None:
    """The custom loader imports pandas in the serving venv; check before GPU time."""
    if not venv_py:
        return "no serving venv python (serving.venv_py or VENV_PY)"
    try:
        proc = subprocess.run(
            [venv_py, "-c", "import pandas"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"cannot run {venv_py}: {exc}"
    if proc.returncode != 0:
        return f"pandas is not importable in {venv_py}: {proc.stderr.strip()[:200]}"
    return None


def bench_params(plan: dict, cells: list[dict], prompts: dict[str, Path]) -> list[dict]:
    """One dict per cell: the AA shape, custom prompts and the shared bench flags."""
    common = dict(DEFAULT_COMMON)
    common.update(plan.get("bench_common") or {})
    common["dataset_name"] = "custom"
    common["no_oversample"] = True
    common.pop("result_dir", None)
    common.pop("result_filename", None)
    rows = []
    for cell in cells:
        row = dict(common)
        row.update(
            {
                key: value
                for key, value in cell.items()
                if key in SWEEP_CONSUMED_KEYS
                or (key not in INTERNAL_KEYS and not key.startswith("_"))
            }
        )
        workload = cell["_workload"]
        row.pop("random_input_len", None)
        row.pop("random_output_len", None)
        row["dataset_path"] = str(prompts[workload["id"]])
        row["custom_output_len"] = workload["output_len"]
        if row.get("backend") == "openai-chat":
            row["skip_chat_template"] = True
        row["temperature"] = plan["sampling"]["temperature"]
        row["top_p"] = plan["sampling"]["top_p"]
        rows.append(row)
    return rows


# ---------------------------------------------------------------- serving
def resolve_serving(
    plan: dict,
    mode: str | None,
    out: Path,
    dry_run: bool = False,
    overlay_check=None,
) -> dict:
    """The explicit serving configuration: overlay, env map, revision and config."""
    serving = dict(plan["serving"])
    selected = mode or serving.get("mode", "overlay")
    if selected not in ("stock", "overlay"):
        _fail(f"serving mode {selected!r} is not stock or overlay")
    venv_py = serving.get("venv_py") or os.environ.get("VENV_PY", "")
    venv_py = venv_py.replace("{VENV_PY}", os.environ.get("VENV_PY", ""))
    vllm_bin = serving.get("vllm_bin") or (
        str(Path(venv_py).parent / "vllm") if venv_py else ""
    )
    revision = serving.get("revision") or _model_revision()
    name = serving.get("name") or str(plan["serve"].get("_benchmark_name", "serve"))
    sources = serving.get("_source") or {}
    if not isinstance(sources, dict):
        # A prose string here used to be iterated character by character, so the
        # failure read "names params that are not set: [' ', ';', 'a', 'c', ...]".
        _fail(
            "serving._source must map each serving.env key and serve param to "
            f"where its value comes from, not {type(sources).__name__}"
        )
    declared = serving.get("env") or {}
    allowed = set(declared) | {key for key in plan["serve"] if key != "_benchmark_name"}
    stale_sources = sorted(set(sources) - allowed)
    if stale_sources and not dry_run:
        _fail(f"serving._source names params that are not set: {stale_sources}")
    ambient_unsourced = sorted(
        key
        for key in os.environ
        if key.startswith(("VLLM_", "SUPERINFER_"))
        and key not in DRIVER_ENV
        and not str(sources.get(key) or "").strip()
    )
    if ambient_unsourced and not dry_run:
        _fail(
            "ambient serving env without a source: "
            + ", ".join(ambient_unsourced)
            + "; unset it or add it to serving.env and serving._source"
        )
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("VLLM_", "SUPERINFER_"))
    }
    env.pop("PYTHONPATH", None)
    env_sources: dict[str, str] = {}
    env_defaults: list[str] = []
    env_stock_skipped: list[str] = []
    serve_sources = {
        key: str(value) for key, value in sources.items() if key in plan["serve"]
    }
    for key in sorted(declared):
        if not str(sources.get(key) or "").strip():
            env_defaults.append(key)
            continue
        if selected == "stock" and key.startswith("SUPERINFER_"):
            env_stock_skipped.append(key)
            continue
        env[key] = str(declared[key])
        env_sources[key] = str(sources[key])
    env["PYTHONUNBUFFERED"] = "1"
    env_sources["PYTHONUNBUFFERED"] = (
        "driver requirement: unbuffered child logs for cell-timeout parsing"
    )
    if selected == "overlay":
        if not venv_py and not dry_run:
            _fail("overlay serving needs serving.venv_py or VENV_PY")
        py_dir = out / "serving" / "python"
        with contextlib.suppress(OSError):
            py_dir.mkdir(parents=True, exist_ok=True)
            link = py_dir / "superinfer"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(REPO_ROOT / "superinfer", target_is_directory=True)
        if venv_py or not dry_run:
            env["PYTHONPATH"] = str(py_dir)
            env_sources["PYTHONPATH"] = (
                "generated superinfer-only symlink dir; makes needs_superinfer "
                "flags importable (vllm/superinfer_flags.py:35)"
            )
        sha = serving.get("overlay_sha") or _overlay_revision()
        if not sha and not dry_run:
            _fail("cannot name the overlay revision (git and overlay.list are absent)")
        config = f"{name}-overlay@{sha or 'unknown'}"
        overlay_sha = sha
        overlay_installed = True
        stock_warning = None
    else:
        env.pop("PYTHONPATH", None)
        wheel = (_pin("vllm_commit") or "unknown")[:9]
        checker = overlay_check or (lambda: _overlay_installed(venv_py))
        overlay_installed = checker()
        stock_warning = None
        if overlay_installed:
            config = f"{name}-stock-env-on-overlaid-venv@{wheel}"
            stock_warning = (
                "the venv contains overlaid vLLM files; this is not a stock wheel"
            )
        elif overlay_installed is False:
            config = f"{name}-stock@{wheel}"
        else:
            config = f"{name}-stock-unverified@{wheel}"
            stock_warning = "could not verify whether the venv is stock"
        overlay_sha = None
    return {
        "mode": selected,
        "config": config,
        "venv_py": venv_py,
        "vllm_bin": vllm_bin,
        "revision": revision or "",
        "model_id": plan["serve"].get("model", ""),
        "model_note": (
            "revision from superinfer/pins.yaml model.revision; whether this is "
            "AA's 1017 release is unverified"
        ),
        "env": env,
        "env_sources": env_sources,
        "env_defaults": env_defaults,
        "env_stock_skipped": env_stock_skipped,
        "ambient_unsourced": ambient_unsourced,
        "serve_sources": serve_sources,
        "serve_values": {key: plan["serve"].get(key) for key in serve_sources},
        "overlay_installed": overlay_installed,
        "stock_warning": stock_warning,
        "sampling": plan["sampling"],
        "overlay_sha": overlay_sha,
        "show_stdout": bool(serving.get("show_stdout", True)),
        "server_ready_timeout": int(serving.get("server_ready_timeout", 900)),
    }


def _overlay_paths() -> list[str]:
    """The vllm/ files this branch overlays, from git or the packed overlay.list."""
    base = _pin("vllm_commit")
    if base:
        try:
            proc = subprocess.run(
                ["git", "diff", "--name-only", base, "HEAD", "--", "vllm"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            proc = None
        if proc is not None and proc.returncode == 0:
            return [path for path in proc.stdout.splitlines() if path]
    listing = REPO_ROOT / "superinfer/align/overlay.list"
    if listing.exists():
        paths = []
        for line in listing.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                paths.append(parts[1])
        return paths
    return []


def _overlay_installed(venv_py: str | None) -> bool | None:
    """Whether the venv's vLLM differs from its wheel RECORD (None when unknown)."""
    paths = _overlay_paths()
    if not paths or not venv_py:
        return None
    try:
        proc = subprocess.run(
            [venv_py, "-I", "-c", OVERLAY_CHECK, *paths],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in proc.stdout.splitlines():
        if line == "OVERLAY-INSTALLED true":
            return True
        if line == "OVERLAY-INSTALLED false":
            return False
    return None


def preflight_overlay(serving: dict) -> str | None:
    if serving["mode"] != "overlay":
        return None
    script = REPO_ROOT / "superinfer/align/node_check.sh"
    if not script.exists():
        return f"missing overlay check {script}"
    env = dict(serving["env"])
    env["VENV_PY"] = serving["venv_py"]
    try:
        proc = subprocess.run(
            ["bash", str(script), "--overlay"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"overlay check failed to run: {exc}"
    for line in proc.stdout.splitlines()[-5:]:
        if line.strip():
            print(f"SERVING-ALIGN: {line.strip()}")
    if proc.returncode != 0 or "ALIGN-NODE PASS" not in proc.stdout:
        tail = proc.stdout.strip().splitlines()[-3:]
        return f"overlay check did not pass ({'; '.join(tail)})"
    return None


def serving_lines(serving: dict) -> list[str]:
    lines = [
        f"SERVING: mode={serving['mode']} config={serving['config']} "
        f"model={serving['model_id']} "
        f"revision={serving['revision'] or 'unverified'} "
        f"vllm={serving['vllm_bin']}"
    ]
    for key in sorted(serving["env"]):
        if key.startswith(("SUPERINFER_", "VLLM_", "PYTHON")):
            lines.append(
                f"SERVING: env {key}={serving['env'][key]} "
                f"source={serving['env_sources'].get(key, 'unrecorded')}"
            )
    for key in serving["env_defaults"]:
        lines.append(f"SERVING: default {key} (no source in plan; code default)")
    for key in serving["env_stock_skipped"]:
        lines.append(f"SERVING: default {key} (stock baseline; plan value not applied)")
    for key, source in sorted(serving["serve_sources"].items()):
        lines.append(
            f"SERVING: serve {key}={serving['serve_values'].get(key, '')} "
            f"source={source}"
        )
    for key in serving["ambient_unsourced"]:
        lines.append(f"SERVING: ambient {key} has no source (a real run refuses this)")
    lines.append(f"SERVING: model_note={serving['model_note']}")
    lines.append(f"SERVING: overlay_installed={serving['overlay_installed']}")
    sampling = serving["sampling"]
    lines.append(
        f"SERVING: sampling temperature={sampling['temperature']} "
        f"top_p={sampling['top_p']} source={sampling['why']}"
    )
    if serving["mode"] == "stock":
        lines.append("SERVING: stock wheel baseline; SUPERINFER_* switches not applied")
    if serving["stock_warning"]:
        lines.append(f"SERVING: WARNING {serving['stock_warning']}")
    return lines


# ---------------------------------------------------------------- sweep paths
def _sanitize_filename(name: str) -> str:
    return name.replace("/", "_").replace("..", "__").strip("'").strip('"')


def _comb_base_path(experiment: Path, serve_name: str, cell_name: str) -> Path:
    """Replica of vllm.benchmarks.sweep.serve._get_comb_base_path, drift-tested."""
    parts = ["SERVE-", serve_name, "BENCH-", cell_name]
    return experiment / _sanitize_filename("-".join(parts))


def _comb_run_path(base: Path, run_number: int) -> Path:
    return base / f"run={run_number}.json"


def run_paths(experiment: Path, serve_name: str, cell_name: str) -> list[Path]:
    """The run=K.json files of one cell, never summary/warmup/failure files."""
    base = _comb_base_path(experiment, serve_name, cell_name)
    if not base.is_dir():
        return []
    return sorted(
        (path for path in base.iterdir() if RUN_RE.match(path.name)),
        key=lambda path: int(RUN_RE.match(path.name).group(1)),
    )


def failure_paths(experiment: Path, serve_name: str, cell_name: str) -> list[Path]:
    base = _comb_base_path(experiment, serve_name, cell_name)
    if not base.is_dir():
        return []
    return sorted(path for path in base.iterdir() if FAILURE_RE.match(path.name))


def server_failure_path(experiment: Path, serve_name: str, plan: dict) -> Path:
    name = serve_name or "default"
    return experiment / _sanitize_filename(f"SERVE-{name}-failure.json")


def _serve_name(plan: dict) -> str:
    return str(plan["serve"].get("_benchmark_name", ""))


def sweep_command(
    plan: dict, out: Path, serving: dict, serve_json: Path, bench_json: Path
) -> list[str]:
    vllm = serving["vllm_bin"] or "vllm"
    serve_cmd = " ".join([vllm, "serve", "--port", "8000"])
    bench_cmd = " ".join([vllm, "bench", "serve", "--port", "8000"])
    cmd = [
        vllm,
        "bench",
        "sweep",
        "serve",
        "--serve-cmd",
        serve_cmd,
        "--bench-cmd",
        bench_cmd,
        "--serve-params",
        str(serve_json),
        "--bench-params",
        str(bench_json),
        "--output-dir",
        str(out / "results"),
        "--experiment-name",
        experiment_name(plan),
        "--num-runs",
        str(plan.get("runs", 1)),
        "--server-ready-timeout",
        str(serving.get("server_ready_timeout", 900)),
        "--continue-on-error",
    ]
    if serving.get("show_stdout"):
        cmd.append("--show-stdout")
    return cmd


# ---------------------------------------------------------------- read results
def _percentile(pairs, want: float) -> float | None:
    for pct, value in pairs or []:
        if abs(float(pct) - want) < 0.5:
            return float(value)
    return None


def _first(data: dict, *keys: str):
    for key in keys:
        value = data.get(key)
        if value is not None:
            return value
    return None


def _p50(data: dict, metric: str) -> float | None:
    value = _percentile(data.get(f"percentiles_{metric}_ms"), 50)
    if value is None:
        value = _first(data, f"p50_{metric}_ms", f"median_{metric}_ms")
    return float(value) if value is not None else None


def _p95(data: dict, metric: str) -> float | None:
    value = _percentile(data.get(f"percentiles_{metric}_ms"), 95)
    if value is None:
        value = _first(data, f"p95_{metric}_ms")
    return float(value) if value is not None else None


def read_cell(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected one benchmark result object")
    e2e = _first(
        data,
        "median_e2el_ms",
        "median_e2e_ms",
        "p50_e2el_ms",
        "p50_e2e_ms",
    )
    return {
        "ttft_p50_ms": _p50(data, "ttft"),
        "ttft_p95_ms": _p95(data, "ttft"),
        "itl_p50_ms": _p50(data, "itl"),
        "itl_p95_ms": _p95(data, "itl"),
        "e2e_p50_ms": float(e2e) if e2e is not None else None,
        "tput": data.get("output_throughput"),
        "req_tput": data.get("request_throughput"),
        "completed": data.get("completed"),
        "num_prompts": data.get("num_prompts"),
        "max_concurrency": data.get("max_concurrency"),
        "input_lens": data.get("input_lens"),
        "output_lens": data.get("output_lens"),
        "ttfts": data.get("ttfts"),
        "itls": data.get("itls"),
        "errors": data.get("errors"),
        "latencies": data.get("latencies"),
        "duration": data.get("duration"),
        "total_output_tokens": data.get("total_output_tokens"),
        "total_input_tokens": data.get("total_input_tokens"),
        "file": path.name,
    }


def _fmt(value, unit: str = "") -> str:
    return f"{value:.2f}{unit}" if isinstance(value, (int, float)) else "n/a"


def _median_of(values) -> float | None:
    measured = [value for value in values if isinstance(value, (int, float))]
    return statistics.median(measured) if measured else None


def _array_count(run: dict) -> int:
    keys = ("ttfts", "itls", "output_lens", "input_lens", "errors", "latencies")
    return max((len(run.get(key) or []) for key in keys), default=0)


def merge_runs(runs: list[dict]) -> dict:
    """Pool the per-request arrays and take the median of the per-run summary fields."""
    if len(runs) == 1:
        merged = dict(runs[0])
        number = int(merged.get("_run_number", 0))
        merged["request_ids"] = [
            f"run{number}-p{index}" for index in range(_array_count(merged))
        ]
        return merged
    merged = {
        "file": f"{len(runs)} runs",
        "runs": len(runs),
        "tput": _median_of(run.get("tput") for run in runs),
        "req_tput": _median_of(run.get("req_tput") for run in runs),
        "ttft_p50_ms": _median_of(run.get("ttft_p50_ms") for run in runs),
        "ttft_p95_ms": _median_of(run.get("ttft_p95_ms") for run in runs),
        "itl_p50_ms": _median_of(run.get("itl_p50_ms") for run in runs),
        "itl_p95_ms": _median_of(run.get("itl_p95_ms") for run in runs),
        "completed": sum(run.get("completed") or 0 for run in runs),
        "num_prompts": sum(run.get("num_prompts") or 0 for run in runs),
    }
    for key in ("ttfts", "itls", "output_lens", "input_lens", "errors", "latencies"):
        merged[key] = []
        for run in runs:
            merged[key].extend(run.get(key) or [])
    merged["request_ids"] = []
    for run in runs:
        number = int(run.get("_run_number", 0))
        merged["request_ids"].extend(
            f"run{number}-p{index}" for index in range(_array_count(run))
        )
    durations = [run.get("duration") for run in runs]
    if all(isinstance(value, (int, float)) for value in durations):
        merged["duration"] = sum(float(value) for value in durations)
    merged["total_output_tokens"] = sum(
        run.get("total_output_tokens")
        if isinstance(run.get("total_output_tokens"), int)
        else sum(run.get("output_lens") or [])
        for run in runs
    )
    merged["total_input_tokens"] = sum(
        run.get("total_input_tokens")
        if isinstance(run.get("total_input_tokens"), int)
        else sum(run.get("input_lens") or [])
        for run in runs
    )
    if isinstance(merged.get("duration"), float) and merged["duration"] > 0:
        merged["output_throughput"] = merged["total_output_tokens"] / merged["duration"]
    return merged


def _endpoint_bucket(kind: str) -> str:
    if kind == "http_429":
        return "http_429"
    if kind in ("timeout", "http_408"):
        return "timeout"
    return "failed"


def aa_metrics(result: dict, expected_output_len: int | None = None) -> dict | None:
    """Per-request AA v3 metrics from `--save-detailed` arrays.

    Output speed is output tokens (including reasoning) over the full request duration,
    TTFT included. Endpoint failures (5xx, 429, timeout, network) are 0 tok/s and stay
    in N; failures on our side (invalid request/response shape) are excluded from the
    speed and reported separately.
    """
    ttfts = result.get("ttfts") or []
    itls = result.get("itls") or []
    outputs = result.get("output_lens") or []
    inputs = result.get("input_lens") or []
    errors = result.get("errors") or []
    if not ttfts or not itls or not outputs:
        return None
    if not (len(ttfts) == len(itls) == len(outputs)):
        return None

    ttft_ms: list[float] = []
    e2e_ms: list[float] = []
    speed: list[float] = []
    total_100_ms: list[float] = []
    counts = {"failed": 0, "http_429": 0, "timeout": 0, "client_failed": 0}
    client_kinds: dict[str, int] = {}
    chunk_gap = 0
    output_mismatch = 0
    for index, (ttft, itl, tokens) in enumerate(zip(ttfts, itls, outputs)):
        error = errors[index] if index < len(errors) else None
        token_count = tokens if isinstance(tokens, int) else 0
        kind = _request_error_kind(error, token_count, None)
        if kind is None:
            span = sum(float(gap) for gap in (itl or []))
            duration = float(ttft or 0.0) + span
            if duration > 0:
                rate = token_count / duration
                speed.append(rate)
                ttft_ms.append(float(ttft or 0.0) * 1000.0)
                e2e_ms.append(duration * 1000.0)
                total_100_ms.append(float(ttft or 0.0) * 1000.0 + 100.0 / rate * 1000.0)
                if len(itl or []) != token_count - 1:
                    chunk_gap += 1
                if (
                    expected_output_len is not None
                    and token_count != expected_output_len
                ):
                    output_mismatch += 1
                continue
            kind = "missing_usage"
        if kind in ENDPOINT_KINDS:
            counts[_endpoint_bucket(kind)] += 1
            speed.append(0.0)
        else:
            counts["client_failed"] += 1
            client_kinds[kind] = client_kinds.get(kind, 0) + 1
    measured_inputs = [
        value for value in inputs if isinstance(value, int) and value > 0
    ]
    measured_outputs = [
        value for value in outputs if isinstance(value, int) and value > 0
    ]
    return {
        "requests": len(ttfts),
        "failed": counts["failed"],
        "http_429": counts["http_429"],
        "timeout": counts["timeout"],
        "client_failed": counts["client_failed"],
        "client_failed_kinds": client_kinds,
        "ttft_p50_ms": statistics.median(ttft_ms) if ttft_ms else None,
        "output_speed_p50": statistics.median(speed) if speed else None,
        "output_speed_mean": statistics.mean(speed) if speed else None,
        "total_response_100_ms": (
            statistics.median(total_100_ms) if total_100_ms else None
        ),
        "e2e_p50_ms": statistics.median(e2e_ms) if e2e_ms else None,
        "input_tokens_p50": (
            statistics.median(measured_inputs) if measured_inputs else None
        ),
        "output_tokens_p50": (
            statistics.median(measured_outputs) if measured_outputs else None
        ),
        "chunk_gap": chunk_gap,
        "output_mismatch": output_mismatch,
    }


def cell_problem(
    workload: dict,
    cell: dict,
    metrics: dict | None,
    runs: int = 1,
    max_error_rate: float = 0.0,
) -> tuple[str, str] | None:
    """(kind, reason) for a runnable cell; kind is FAIL or NOT-AA."""
    if metrics is None:
        return (
            "NOT-AA",
            "no per-request ttfts/itls/output_lens (run failed, or save_detailed off)",
        )
    expected_requests = cell["num_prompts"] * runs
    if metrics["requests"] != expected_requests:
        return (
            "FAIL",
            f"requests={metrics['requests']} != num_prompts={expected_requests}",
        )
    if metrics["output_mismatch"] > 0:
        return (
            "FAIL",
            f"{metrics['output_mismatch']} requests missed the fixed output length "
            f"{workload['output_len']}",
        )
    error_count = metrics["failed"] + metrics["http_429"] + metrics["timeout"]
    error_rate = error_count / metrics["requests"] if metrics["requests"] else 1.0
    if error_rate > max_error_rate:
        return (
            "FAIL",
            f"error_rate={error_rate:.4f} > max_error_rate={max_error_rate:.4f} "
            f"({error_count}/{metrics['requests']} endpoint failures, "
            f"{metrics['client_failed']} client-side)",
        )
    if metrics["client_failed"] > 0:
        kinds = ", ".join(
            f"{kind}={count}"
            for kind, count in sorted(metrics["client_failed_kinds"].items())
        )
        return (
            "FAIL",
            f"client_failed={metrics['client_failed']} ({kinds}); the client and "
            "prompts are fixed, so the server rejected a valid request",
        )
    if metrics["output_speed_p50"] is None:
        return (
            "FAIL",
            f"no measurable requests ({metrics['client_failed']} client-side failures)",
        )
    measured_input = metrics["input_tokens_p50"]
    if measured_input is None:
        return "NOT-AA", "no measured input token count"
    expected_input = workload["input_len"]
    tolerance = max(50.0, AA_INPUT_TOLERANCE * expected_input)
    if abs(measured_input - expected_input) > tolerance:
        return (
            "NOT-AA",
            f"input_tokens_p50={measured_input:.0f} is outside ~{expected_input} "
            f"(+/-{AA_INPUT_TOLERANCE:.0%})",
        )
    return None


def aa_map_lines(plan: dict, serving: dict | None = None) -> list[str]:
    """The AA definitions and this tool's mapping, printed into every run log."""
    aa = plan["aa"]
    levels = ",".join(str(level) for level in aa["concurrency"])
    lines = [f"AA-MAP: source={aa['source']}"]
    if serving is not None:
        lines.append(f"AA-MAP: config={serving['config']}")
    for workload in aa["workloads"]:
        status = "NOT-AA" if workload.get("not_aa") else "runnable"
        cells = (
            "none" if workload.get("not_aa") else f"aa-{workload['id']}-c{{{levels}}}"
        )
        lines.append(
            f"AA-MAP: workload={workload['id']} "
            f"definition={workload['definition']!r} "
            f"input_len={workload['input_len']} "
            f"output_len={workload['output_len']} (ours, not AA) "
            f"cells={cells} status={status}"
        )
        if workload.get("not_aa"):
            lines.append(
                f"AA-MAP: workload={workload['id']} status=NOT-AA "
                f"reason={workload['not_aa']!r}"
            )
    lines += [
        (
            "AA-MAP: metric=ttft definition='request sent to first token "
            "(the first reasoning token for reasoning models)' "
            "source='per-request ttfts[i] x 1000, P50 over successful requests' "
            "status='same definition and units; the window differs'"
        ),
        (
            "AA-MAP: metric=output_speed definition='output tokens incl. reasoning "
            "/ full request duration incl. TTFT' "
            "source='output_lens[i] / (ttfts[i] + sum(itls[i])), P50 and mean "
            "over all requests; endpoint failures count as 0 tok/s' "
            "status='same definition; failures counted against the endpoint'"
        ),
        (
            "AA-MAP: metric=total_response_100 "
            "definition='TTFT + 100 / output_speed' "
            "source='per-request TTFT + 100/output_speed, P50' "
            "status='derived from the per-request values, not summary fields'"
        ),
        (
            "AA-MAP: metric=e2e definition='time for the full response' "
            "source='ttft + sum(itls[i]), P50 over successful requests' "
            "status='same definition and units'"
        ),
        (
            "AA-MAP: metric=time_to_first_answer_token definition='time to the "
            "first answer token after any thinking' source='n/a' "
            "status='NOT-AA: the client records no reasoning/answer boundary'"
        ),
        (
            "AA-MAP: metric=answer_tokens definition='the old >=1000/1500/2000 "
            "answer-token minimums are ours, not AA methodology' "
            "source='custom_output_len fixes the output length; successful "
            "requests must hit it exactly' "
            "status='ours; reasoning/answer split remains unverified'"
        ),
        (
            "AA-MAP: prompt='unique generated long-form prompt per AA' "
            "source='aa-prompts-<workload>.jsonl custom prompts at the same "
            "length, no oversampling' "
            "status='shape match only; AA-shaped, not an AA headline'"
        ),
        (
            "AA-MAP: failures='endpoint errors (5xx, 429, timeout, network) count "
            "as 0 tok/s and stay in N' source='errors[] strings' "
            "status='AA rule; client-side failures are excluded from the speed and "
            "reported separately as client_failed'"
        ),
        (
            f"AA-MAP: sampling='temperature={plan['sampling']['temperature']} "
            f"top_p={plan['sampling']['top_p']} for reasoning models' "
            "source='vllm bench serve --temperature/--top-p merge into extra_body, "
            "which the openai-chat payload sends' "
            "status='AA perf rule; DSV4.1 Flash 1017 lab-recommended value "
            "unverified; speculative acceptance is below greedy'"
        ),
        (
            "AA-MAP: aggregation='AA endpoint value is the mean of run medians "
            "over 5 days, runs every 6h' source='P50 over requests in one boot' "
            "status='window and aggregation deviation'"
        ),
        (
            "AA-MAP: scenarios='AA publishes single requests and a concurrent "
            "workload; it does not publish the concurrency level' "
            "source='aa.single_concurrency=1; the parallel level is our requested "
            f"c={plan['aa']['parallel_concurrency']}' "
            "status='c=1 is AA-shaped; c>1, including c=10, is ours, not published'"
        ),
    ]
    return lines


def scenario_of(workload_id: str, concurrency: int, plan: dict) -> tuple[str, bool]:
    """Name the load scenario; AA publishes single requests, not the level."""
    aa = plan["aa"]
    if concurrency == aa["single_concurrency"]:
        return "single", True
    if (
        workload_id == aa["parallel_workload"]
        and concurrency == aa["parallel_concurrency"]
    ):
        return "parallel", False
    return "throughput", False


def not_aa_lines(skipped: list[dict]) -> list[str]:
    return [
        f"NOT-AA: workload={workload['id']} reason={workload['not_aa']}"
        for workload in skipped
    ]


def aa_lines(
    cells: dict[str, dict],
    results: dict[str, dict],
    plan: dict,
    serving: dict,
    failed: dict[str, str],
) -> tuple[list[str], int]:
    """AA-CELL / NOT-AA / SWEEP-FAIL lines, and how many cells failed their check."""
    lines = []
    failures = 0
    for name in sorted(cells):
        cell = cells[name]
        workload = cell["_workload"]
        concurrency = cell["_concurrency"]
        scenario, published = scenario_of(workload["id"], concurrency, plan)
        diagnostic = bool(cell.get("_diagnostic"))
        if name in failed:
            if not diagnostic:
                failures += 1
            lines.append(
                f"SWEEP-FAIL: workload={workload['id']} cell={name} "
                f"concurrency={concurrency} scenario={scenario} "
                f"diagnostic={'true' if diagnostic else 'false'} "
                f"reason={failed[name]} config={serving['config']}"
            )
            continue
        result = results.get(name)
        if result is None:
            if not diagnostic:
                failures += 1
            lines.append(
                f"NOT-AA: workload={workload['id']} cell={name} "
                f"concurrency={concurrency} scenario={scenario} "
                f"diagnostic={'true' if diagnostic else 'false'} "
                "reason=no result JSON (the cell failed or did not run); "
                f"config={serving['config']}"
            )
            continue
        metrics = aa_metrics(result, workload["output_len"])
        problem = cell_problem(
            workload,
            cell,
            metrics,
            plan.get("runs", 1),
            plan.get("max_error_rate", 0.0),
        )
        if problem is not None:
            if not diagnostic:
                failures += 1
            kind, reason = problem
            prefix = "SWEEP-FAIL" if kind == "FAIL" else "NOT-AA"
            lines.append(
                f"{prefix}: workload={workload['id']} cell={name} "
                f"concurrency={concurrency} scenario={scenario} "
                f"diagnostic={'true' if diagnostic else 'false'} "
                f"reason={reason} config={serving['config']} "
                f"MEASURED({result.get('file', 'unknown')})"
            )
            continue
        error_rate = (
            (metrics["failed"] + metrics["http_429"] + metrics["timeout"])
            / metrics["requests"]
            if metrics["requests"]
            else 1.0
        )
        lines.append(
            f"AA-CELL: workload={workload['id']} cell={name} "
            f"concurrency={concurrency} scenario={scenario} "
            f"headline={'false' if diagnostic else 'true'} "
            f"aa_scenario_published={'true' if published else 'false'} "
            f"config={serving['config']} "
            f"ttft_p50_ms={_fmt(metrics['ttft_p50_ms'])} "
            f"output_speed_p50={_fmt(metrics['output_speed_p50'], 'tok/s')} "
            f"output_speed_mean={_fmt(metrics['output_speed_mean'], 'tok/s')} "
            f"throughput={_fmt(result.get('tput'), 'tok/s')} "
            f"total_response_100_ms={_fmt(metrics['total_response_100_ms'])} "
            f"e2e_p50_ms={_fmt(metrics['e2e_p50_ms'])} "
            f"itl_p50_ms={_fmt(result.get('itl_p50_ms'))} "
            f"requests={metrics['requests']} failed={metrics['failed']} "
            f"http_429={metrics['http_429']} timeout={metrics['timeout']} "
            f"client_failed={metrics['client_failed']} "
            f"error_rate={error_rate:.4f} "
            f"runs={result.get('runs', 1)} "
            f"input_tokens_p50={_fmt(metrics['input_tokens_p50'])} "
            f"output_tokens_p50={_fmt(metrics['output_tokens_p50'])} "
            f"output_mismatch={metrics['output_mismatch']} "
            "answer_tokens=unverified "
            f"chunk_gap={metrics['chunk_gap']} prompt=custom "
            f"sampling=temperature:{plan['sampling']['temperature']},"
            f"top_p:{plan['sampling']['top_p']} "
            f"window=single-boot MEASURED({result.get('file', 'unknown')})"
        )
    return lines, failures


def throughput_lines(
    cells: dict[str, dict], results: dict[str, dict], config: str
) -> list[str]:
    lines = []
    for name in sorted(results):
        result = results[name]
        cell = cells.get(name)
        concurrency = cell["_concurrency"] if cell else "n/a"
        lines.append(
            f"THROUGHPUT: cell={name} concurrency={concurrency} "
            f"config={config} "
            f"tput_aggregate={_fmt(result.get('tput'), 'tok/s')} "
            f"req_s={_fmt(result.get('req_tput'))} "
            f"ttft_p50_ms={_fmt(result.get('ttft_p50_ms'))} "
            f"ttft_p95_ms={_fmt(result.get('ttft_p95_ms'))} "
            f"completed={result.get('completed')} "
            f"MEASURED({result.get('file', 'unknown')}) (ours, not an AA metric)"
        )
    return lines


def summary_rows(cells: dict[str, dict], results: dict[str, dict]) -> list[str]:
    """Per-workload throughput knee across the concurrency axis (not an AA metric)."""
    grouped: dict[str, list[tuple[str, dict, dict]]] = {}
    for name, result in results.items():
        cell = cells.get(name)
        if cell is None:
            continue
        if not isinstance(result.get("tput"), (int, float)):
            continue
        grouped.setdefault(cell["_workload"]["id"], []).append((name, cell, result))
    if not grouped:
        return ["SWEEP-KNEE: FAIL no throughput in any cell"]
    lines = []
    for workload_id in sorted(grouped):
        name, cell, result = max(grouped[workload_id], key=lambda item: item[2]["tput"])
        lines.append(
            f"SWEEP-KNEE: workload={workload_id} cell={name} "
            f"concurrency={cell['_concurrency']} "
            f"tput={result['tput']:.2f}tok/s axis=throughput "
            f"MEASURED({result.get('file', 'unknown')})"
        )
    return lines


def collect_results(
    out: Path, plan: dict, cells: list[dict]
) -> tuple[dict[str, dict], dict[str, str]]:
    """Read run files and failure files; a failure makes its cell FAIL, not MEASURED."""
    experiment = experiment_dir(out, plan)
    serve_name = _serve_name(plan)
    results: dict[str, dict] = {}
    failed: dict[str, str] = {}
    server_failure = server_failure_path(experiment, serve_name, plan)
    server_error = None
    if server_failure.exists():
        try:
            detail = json.loads(server_failure.read_text())
            server_error = (
                f"server combination failed: {detail.get('error_type')}: "
                f"{detail.get('error')}"
            )
        except (OSError, ValueError):
            server_error = f"server combination failed: {server_failure.name}"
        print(f"SWEEP-FAIL: {server_error}")
    for cell in cells:
        name = cell["_benchmark_name"]
        failures = failure_paths(experiment, serve_name, name)
        if failures:
            details = []
            for path in failures:
                try:
                    payload = json.loads(path.read_text())
                except (OSError, ValueError):
                    payload = {}
                details.append(
                    f"{path.name}: {payload.get('error_type', '?')}: "
                    f"{str(payload.get('error', '')).splitlines()[0][:160]}"
                )
            failed[name] = "; ".join(details)
            continue
        runs = []
        for path in run_paths(experiment, serve_name, name):
            try:
                measured = read_cell(path)
            except (json.JSONDecodeError, ValueError) as exc:
                print(f"SWEEP: cell={name} unreadable run {path.name}: {exc}")
                continue
            measured["file"] = f"{name}/{path.name}"
            match = RUN_RE.match(path.name)
            measured["_run_number"] = int(match.group(1)) if match else 0
            runs.append(measured)
        if runs:
            merged = merge_runs(runs)
            if len(runs) > 1:
                merged["file"] = f"{name} x{len(runs)}"
            results[name] = merged
        elif server_error is not None:
            failed[name] = server_error
    return results, failed


# ---------------------------------------------------------------- per-cell records
def _request_error_kind(
    error, output_tokens: int | None, expected_output_len: int | None
) -> str | None:
    """AA's endpoint/client vocabulary for one request; None means ok.

    Pass `expected_output_len=None` to skip the fixed-length shape check.
    """
    if error:
        text = str(error)
        if TIMEOUT_RE.search(text):
            return "timeout"
        if HTTP_408_RE.search(text):
            return "http_408"
        if RATE_LIMIT_RE.search(text):
            return "http_429"
        if HTTP_5XX_RE.search(text):
            return "http_5xx"
        if NETWORK_RE.search(text):
            return "network"
        if HTTP_4XX_RE.search(text):
            return "http_4xx"
        return "client_invalid"
    if output_tokens is None or output_tokens <= 0:
        return "missing_usage"
    if expected_output_len is not None and output_tokens != expected_output_len:
        return "shape_miss"
    return None


def request_records(result: dict, expected_output_len: int) -> list[dict]:
    """Per-request rows in dataset order, every attempt included.

    `vllm bench serve` collects `asyncio.gather` results in dispatch order, so the
    arrays and `request_ids` describe the same prompts across runs and configs.
    """
    ttfts = result.get("ttfts") or []
    itls = result.get("itls") or []
    outputs = result.get("output_lens") or []
    inputs = result.get("input_lens") or []
    latencies = result.get("latencies") or []
    errors = result.get("errors") or []
    request_ids = result.get("request_ids") or []
    count = max(
        len(ttfts),
        len(itls),
        len(outputs),
        len(inputs),
        len(latencies),
        len(errors),
        len(request_ids),
    )
    records = []
    for index in range(count):
        ttft = ttfts[index] if index < len(ttfts) else None
        spans = itls[index] if index < len(itls) else None
        tokens = outputs[index] if index < len(outputs) else None
        prompt_tokens = inputs[index] if index < len(inputs) else None
        latency = latencies[index] if index < len(latencies) else None
        error = errors[index] if index < len(errors) else None
        if isinstance(latency, (int, float)) and latency > 0:
            duration = float(latency)
        elif isinstance(ttft, (int, float)):
            duration = float(ttft) + sum(float(gap) for gap in (spans or []))
            if duration <= 0:
                duration = None
        else:
            duration = None
        token_count = tokens if isinstance(tokens, int) else None
        kind = _request_error_kind(error, token_count, expected_output_len)
        records.append(
            {
                "request_id": (
                    request_ids[index] if index < len(request_ids) else f"p{index}"
                ),
                "output_tokens": (
                    token_count if token_count is not None and token_count > 0 else None
                ),
                "duration_s": duration,
                "ttft_s": float(ttft) if isinstance(ttft, (int, float)) else None,
                "prompt_tokens": (
                    prompt_tokens if isinstance(prompt_tokens, int) else None
                ),
                "ok": kind is None,
                "error_kind": kind,
                "endpoint_failure": kind in ENDPOINT_KINDS,
            }
        )
    return records


def request_speeds(records: list[dict]) -> list[float]:
    """AA v3 speeds: tokens / full duration incl. TTFT; endpoint failures are 0.

    Client-side failures are not the endpoint's and are excluded from N.
    """
    speeds = []
    for record in records:
        if record["ok"]:
            tokens = record["output_tokens"]
            duration = record["duration_s"]
            if tokens and duration and duration > 0:
                speeds.append(tokens / duration)
        elif record["endpoint_failure"]:
            speeds.append(0.0)
    return speeds


def cell_record(
    cell: dict, result: dict, plan: dict, serving: dict, run_meta: dict
) -> dict:
    """The machine-readable per-cell record consumed by aa_scorecard.py."""
    workload = cell["_workload"]
    records = request_records(result, workload["output_len"])
    speeds = request_speeds(records)
    endpoint_failures = sum(1 for record in records if record["endpoint_failure"])
    client_failures = sum(
        1
        for record in records
        if record["error_kind"] and not record["endpoint_failure"]
    )
    duration = result.get("duration")
    wall_clock = (
        float(duration) if isinstance(duration, (int, float)) and duration > 0 else None
    )
    total_output = sum(record["output_tokens"] or 0 for record in records)
    aggregate = result.get("output_throughput")
    if wall_clock is not None:
        aggregate = total_output / wall_clock
    return {
        "schema_version": 1,
        "run_id": run_meta["run_id"],
        "config": serving["config"],
        "model": serving["model_id"],
        "model_revision": serving["revision"] or None,
        "plan_hash": run_meta["plan_hash"],
        "serving_hash": run_meta["serving_hash"],
        "sampling_profile": run_meta["sampling_profile"],
        "workload": workload["id"],
        "concurrency": cell["_concurrency"],
        "cell": cell["_benchmark_name"],
        "headline": not cell.get("_diagnostic"),
        "num_prompts": cell["num_prompts"],
        "runs": result.get("runs", 1),
        "wall_clock_s": wall_clock,
        "output_tokens_total": total_output,
        "speed_p50": statistics.median(speeds) if speeds else None,
        "speed_mean": statistics.mean(speeds) if speeds else None,
        "aggregate_throughput": (
            float(aggregate) if isinstance(aggregate, (int, float)) else None
        ),
        "endpoint_failures": endpoint_failures,
        "client_failures": client_failures,
        "requests": records,
    }


def write_cell_records(
    out: Path,
    cells: dict[str, dict],
    results: dict[str, dict],
    plan: dict,
    serving: dict,
    run_meta: dict,
) -> list[str]:
    """Write `<out>/cells/<cell>.json` plus the sweep manifest at the output root."""
    written = []
    for name in sorted(cells):
        result = results.get(name)
        if result is None:
            continue
        workload = cells[name]["_workload"]
        if aa_metrics(result, workload["output_len"]) is None:
            continue
        record = cell_record(cells[name], result, plan, serving, run_meta)
        path = out / "cells" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2))
        written.append(f"cells/{name}.json")
    manifest = {
        "schema_version": 1,
        "run_id": run_meta["run_id"],
        "config": serving["config"],
        "model": serving["model_id"],
        "model_revision": serving["revision"] or None,
        "plan_hash": run_meta["plan_hash"],
        "serving_hash": run_meta["serving_hash"],
        "sampling_profile": run_meta["sampling_profile"],
        "node_usd_per_hour": run_meta["node_usd_per_hour"],
        "headline_concurrency": headline_concurrency(plan),
        "cells": written,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep-manifest.json").write_text(json.dumps(manifest, indent=2))
    return written


def run_metadata(plan_path: Path, out: Path, plan: dict) -> dict:
    """Provenance the scorecard needs to gate NOT-COMPARABLE and cost."""
    plan_hash = (
        hashlib.sha256(plan_path.read_bytes()).hexdigest()
        if plan_path.exists()
        else None
    )
    serving_path = out / "serving.json"
    serving_hash = (
        hashlib.sha256(serving_path.read_bytes()).hexdigest()
        if serving_path.exists()
        else None
    )
    price = os.environ.get("SUPERINFER_PRICE_PER_HOUR", "").strip()
    try:
        node_usd = float(price) if price else None
    except ValueError:
        node_usd = None
    return {
        "run_id": (
            f"{experiment_name(plan)}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        ),
        "plan_hash": plan_hash,
        "serving_hash": serving_hash,
        "sampling_profile": (
            f"temperature={plan['sampling']['temperature']},"
            f"top_p={plan['sampling']['top_p']}"
        ),
        "node_usd_per_hour": node_usd,
    }


# ---------------------------------------------------------------- processes
def _signal_group(pgid: int, sig: int) -> None:
    if pgid <= 1:
        return
    with contextlib.suppress(OSError):
        os.killpg(pgid, sig)


def _group_alive(pgid: int) -> bool:
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _group_start(pgid: int) -> str | None:
    """Wall-clock start of the group leader, used as the identity of a pgid."""
    try:
        result = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pgid)],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _remembered_group_alive(pgid: int) -> bool:
    """True only when the remembered group still has the start time we recorded.

    Once our server exits the OS may recycle its pgid for an unrelated process;
    comparing the leader's start time keeps the driver from signalling that one.
    A group whose start time could not be recorded is never signalled.
    """
    started = _SERVER_GROUPS.get(pgid)
    if started is None:
        return False
    return _group_start(pgid) == started


def _descendant_groups(root_pid: int) -> set[int]:
    """Process groups of root_pid's live descendants.

    The sweep starts `vllm serve` with start_new_session=True
    (`vllm/benchmarks/sweep/server.py:47-53`), so the server sits in its own group;
    killing only the sweep's group would leave it running.
    """
    try:
        listing = subprocess.run(
            ["ps", "-eo", "pid=,ppid=,pgid=,stat="],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    children: dict[int, list[tuple[int, int]]] = {}
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if parts[3].startswith("Z"):
            continue
        children.setdefault(ppid, []).append((pid, pgid))
    groups: set[int] = set()
    seen = {root_pid}
    stack = [root_pid]
    while stack:
        for pid, pgid in children.get(stack.pop(), []):
            if pid in seen:
                continue
            seen.add(pid)
            stack.append(pid)
            groups.add(pgid)
    return groups


def _terminate_groups(groups, grace: float = 5.0) -> None:
    """SIGTERM each group, then SIGKILL whatever survives the grace period."""
    groups = {pgid for pgid in groups if pgid > 1}
    for pgid in groups:
        _signal_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and any(_group_alive(pgid) for pgid in groups):
        time.sleep(0.1)
    for pgid in groups:
        _signal_group(pgid, signal.SIGKILL)


def _kill_group(proc: subprocess.Popen | None) -> int:
    """Gracefully stop `proc` and every verified server group seen while it ran."""
    groups = {pgid for pgid in _SERVER_GROUPS if _remembered_group_alive(pgid)}
    if proc is not None and proc.poll() is None:
        groups.add(proc.pid)
        _SERVER_GROUPS.setdefault(proc.pid, _group_start(proc.pid))
        for pgid in _descendant_groups(proc.pid):
            groups.add(pgid)
            _SERVER_GROUPS.setdefault(pgid, _group_start(pgid))
    _terminate_groups(groups)
    _SERVER_GROUPS.clear()
    if proc is None:
        return 0
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=30)
    return proc.returncode if proc.returncode is not None else -signal.SIGKILL


def _install_signal_handlers() -> None:
    def handler(signum, frame):
        global _SIGNAL
        _SIGNAL = signum
        if _ACTIVE_CHILD is not None:
            _signal_group(_ACTIVE_CHILD.pid, signal.SIGTERM)

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


def run_sweep(
    cmd: list[str],
    log_path: Path,
    env: dict,
    *,
    timeout_s: float,
    cell_timeout_s: float,
    cells: list[dict],
    dry_run: bool,
) -> tuple[int, str | None, int | None]:
    """Run the sweep and stop the sweep and its server groups on timeout or signal.

    Returns (returncode, timeout reason, signal number); exactly one of the last two
    is set when the driver stopped the run itself.
    """
    global _ACTIVE_CHILD
    print("RUN:", " ".join(cmd), flush=True)
    if dry_run:
        return 0, None, None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=REPO_ROOT,
            env=env,
            start_new_session=True,
        )
        _ACTIVE_CHILD = proc
        groups = {proc.pid}
        _SERVER_GROUPS.setdefault(proc.pid, _group_start(proc.pid))
        started = time.monotonic()
        cell_started = None
        current_cell = None
        cell_index = 0
        position = 0
        try:
            while proc.poll() is None:
                now = time.monotonic()
                for pgid in _descendant_groups(proc.pid):
                    groups.add(pgid)
                    _SERVER_GROUPS.setdefault(pgid, _group_start(pgid))
                with contextlib.suppress(OSError):
                    with log_path.open("rb") as reader:
                        reader.seek(position)
                        chunk = reader.read()
                        position = reader.tell()
                    for raw in chunk.splitlines():
                        line = raw.decode("utf-8", "replace")
                        if "[BEGIN BENCHMARK]" in line:
                            current_cell = (
                                cells[cell_index]["_benchmark_name"]
                                if cell_index < len(cells)
                                else f"cell#{cell_index}"
                            )
                            cell_started = now
                        elif any(
                            marker in line
                            for marker in (
                                "[END BENCHMARK]",
                                "[FAILED BENCHMARK]",
                                "[SKIPPED BENCHMARK]",
                            )
                        ):
                            if cell_index < len(cells):
                                cell_index += 1
                            cell_started = None
                if _SIGNAL is not None:
                    return _kill_group(proc), None, _SIGNAL
                if cell_started is not None and now - cell_started > cell_timeout_s:
                    return (
                        _kill_group(proc),
                        f"cell {current_cell} exceeded {cell_timeout_s:.0f}s",
                        None,
                    )
                if now - started > timeout_s:
                    return (
                        _kill_group(proc),
                        f"whole sweep exceeded {timeout_s:.0f}s",
                        None,
                    )
                time.sleep(0.5)
            if _SIGNAL is not None:
                return _kill_group(proc), None, _SIGNAL
            return proc.returncode, None, None
        finally:
            if proc.poll() is not None:
                leftover = {
                    pgid
                    for pgid in groups
                    if _group_alive(pgid) and _remembered_group_alive(pgid)
                }
            else:
                leftover = groups
            if leftover:
                _terminate_groups(leftover, grace=2.0)
            _ACTIVE_CHILD = None
            _SERVER_GROUPS.clear()


def run_extra(
    step: dict, out: Path, env: dict, dry_run: bool, default_timeout_min: float
) -> tuple[int, bool]:
    """Run one extra under its own timeout; a hung extra can never block the run."""
    cmd = [part.replace("{out}", str(out)) for part in step["cmd"]]
    log_path = out / f"extra-{step['name']}.log"
    if dry_run:
        print("RUN:", " ".join(cmd), flush=True)
        return 0, False
    timeout_min = float(step.get("timeout_min", default_timeout_min))
    return _run_process(cmd, log_path, env, timeout_min * 60.0)


def _run_process(
    cmd: list[str], log_path: Path, env: dict, timeout_s: float
) -> tuple[int, bool]:
    global _ACTIVE_CHILD
    print("RUN:", " ".join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=REPO_ROOT,
            env=env,
            start_new_session=True,
        )
        _ACTIVE_CHILD = proc
        try:
            proc.wait(timeout=timeout_s if timeout_s > 0 else None)
            return proc.returncode, False
        except subprocess.TimeoutExpired:
            return _kill_group(proc), True
        finally:
            _ACTIVE_CHILD = None


def expectation_problem(step: dict, out: Path) -> str | None:
    """An extra passes only if its declared output exists and parses to a real value."""
    spec = step.get("expect") or {}
    for template in spec.get("files", []):
        path = Path(template.replace("{out}", str(out)))
        if not path.is_file():
            return f"missing expected file {path}"
    for template in spec.get("json", []):
        path = Path(template.replace("{out}", str(out)))
        try:
            json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            return f"expected JSON {path} does not parse: {exc}"
    for item in spec.get("regex", []):
        path = Path(item["path"].replace("{out}", str(out)))
        try:
            text = path.read_text(errors="replace")
        except OSError as exc:
            return f"missing expected file {path}: {exc}"
        match = re.search(item["pattern"], text, re.MULTILINE)
        if match is None:
            return f"expected pattern did not match {path}"
        if item.get("number_group"):
            try:
                value = float(match.group(int(item["number_group"])))
            except (ValueError, IndexError):
                return f"expected number in {path} did not parse"
            if not math.isfinite(value):
                return f"expected number in {path} is not finite ({value})"
    return None


# ---------------------------------------------------------------- cleanup
def _container_credentials() -> tuple[str | None, str | None]:
    cid = os.environ.get("CONTAINER_ID") or ""
    if not cid:
        label = Path("/root/.vast_containerlabel")
        if label.is_file():
            cid = label.read_text().strip()
            if cid.startswith("C."):
                cid = cid[2:]
    key = os.environ.get("CONTAINER_API_KEY") or os.environ.get(
        "VAST_CONTAINER_API_KEY"
    )
    if not key:
        environ = Path("/proc/1/environ")
        if environ.is_file():
            for entry in environ.read_bytes().split(b"\0"):
                for name in (b"CONTAINER_API_KEY=", b"VAST_CONTAINER_API_KEY="):
                    if entry.startswith(name):
                        key = entry[len(name) :].decode("utf-8", "replace")
    return cid or None, key or None


def stop_command() -> tuple[list[str], dict] | None:
    """The instance-scoped stop the box can run itself; never the account key."""
    cid, key = _container_credentials()
    if not cid or not key:
        return None
    env = {**os.environ, "VAST_API_KEY": key}
    vastai = shutil.which("vastai")
    if vastai:
        return [vastai, "stop", "instance", cid], env
    uv = shutil.which("uv")
    if uv is None:
        candidate = Path("/data/venv.dl/uv/uv")
        uv = str(candidate) if candidate.is_file() else None
    if uv:
        return [uv, "tool", "run", "vastai", "stop", "instance", cid], env
    return None


def self_destruct() -> bool:
    stop = stop_command()
    if stop is None:
        print("SELF-DESTRUCT: FAIL no instance-scoped CONTAINER_ID/CONTAINER_API_KEY")
        return False
    cmd, env = stop
    print(f"SELF-DESTRUCT: RUN {' '.join(cmd[:-1])} <instance>")
    try:
        code = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=120
        ).returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"SELF-DESTRUCT: FAIL {type(exc).__name__}: {exc}")
        return False
    print(f"SELF-DESTRUCT: {'PASS' if code == 0 else f'FAIL rc={code}'}")
    return code == 0


# ---------------------------------------------------------------- notify
def start_notify(out: Path, plan: dict, enabled: bool) -> subprocess.Popen | None:
    """Start the progress poster and wait briefly for its start post."""
    if not enabled and not os.environ.get("SUPERINFER_NOTIFY_WEBHOOK"):
        return None
    script = Path(__file__).resolve().parents[1] / "notify/run_notify.py"
    ready = out / "notify.ready"
    with contextlib.suppress(OSError):
        ready.unlink()
    process = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--run-dir",
            str(out),
            "--budget-min",
            str(plan["budget_min"]),
            "--ready-file",
            str(ready),
        ]
    )
    deadline = time.monotonic() + 5.0
    while not ready.exists() and process.poll() is None:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return process


def stop_notify(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


# ---------------------------------------------------------------- main
def write_params(
    plan: dict, out: Path, cells: list[dict], prompts: dict[str, Path], serving: dict
) -> tuple[Path, Path]:
    serve_record = dict(plan["serve"])
    if serving["revision"]:
        serve_record["revision"] = serving["revision"]
    serve_json = out / "serve-params.json"
    bench_json = out / "bench-params.json"
    serve_json.write_text(json.dumps([serve_record], indent=2))
    bench_json.write_text(json.dumps(bench_params(plan, cells, prompts), indent=2))
    return serve_json, bench_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path(__file__).with_name("plan.json")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-extra", action="store_true")
    parser.add_argument(
        "--reuse-results",
        action="store_true",
        help="read an existing out/results/<experiment> instead of refusing it",
    )
    parser.add_argument(
        "--serving",
        choices=("stock", "overlay"),
        default=None,
        help="serving configuration; overrides plan.serving.mode",
    )
    parser.add_argument(
        "--notify",
        action="store_true",
        help="start the progress notifier even without SUPERINFER_NOTIFY_WEBHOOK",
    )
    args = parser.parse_args()

    plan = load_plan(args.plan)
    out = args.out
    cells, skipped = bench_cells(plan)
    cell_map = {cell["_benchmark_name"]: cell for cell in cells}
    failures: list[str] = []
    started_run = False
    notifier = None

    experiment_existed = experiment_dir(out, plan).exists()
    if experiment_existed and not args.reuse_results and not args.dry_run:
        print(
            f"PLAN: FAIL stale output dir {experiment_dir(out, plan)} exists; "
            "use a fresh --out or --reuse-results to read it"
        )
        return 1

    out.mkdir(parents=True, exist_ok=True)
    serving = resolve_serving(plan, args.serving, out, dry_run=args.dry_run)
    prompts, prompt_problems, prompt_missing = prepare_prompts(plan, out, args.dry_run)
    serving_json = {
        key: serving[key]
        for key in ("mode", "config", "revision", "overlay_sha", "vllm_bin")
    }
    serving_json["model"] = {
        "id": serving["model_id"],
        "revision": serving["revision"],
        "revision_source": "superinfer/pins.yaml model.revision",
        "note": serving["model_note"],
    }
    serving_json["env"] = {
        key: value
        for key, value in serving["env"].items()
        if key.startswith(("SUPERINFER_", "VLLM_", "PYTHON"))
    }
    serving_json["sampling"] = serving["sampling"]
    serving_json["env_sources"] = serving["env_sources"]
    serving_json["env_defaults"] = serving["env_defaults"]
    serving_json["env_stock_skipped"] = serving["env_stock_skipped"]
    serving_json["serve_sources"] = serving["serve_sources"]
    serving_json["serve_values"] = serving["serve_values"]
    serving_json["overlay_installed"] = serving["overlay_installed"]
    serving_json["stock_warning"] = serving["stock_warning"]
    serving_json["ambient_unsourced"] = serving["ambient_unsourced"]

    if not args.dry_run:
        problems = list(prompt_problems)
        problems += [f"prompt set missing for workload {wid}" for wid in prompt_missing]
        pandas_problem = preflight_pandas(serving["venv_py"])
        if pandas_problem:
            problems.append(pandas_problem)
        if not serving["vllm_bin"] or not Path(serving["vllm_bin"]).exists():
            problems.append(f"vllm executable not found at {serving['vllm_bin']}")
        overlay_problem = preflight_overlay(serving)
        if overlay_problem:
            problems.append(overlay_problem)
        if plan.get("self_destruct") and stop_command() is None:
            problems.append(
                "self_destruct is on but no instance-scoped stop path exists "
                "(CONTAINER_ID/CONTAINER_API_KEY + vastai or uv)"
            )
        if problems:
            for problem in problems:
                print(f"SERVING: FAIL {problem}")
            return 1
        serving_json["preflight"] = "PASS"
    else:
        for wid in prompt_missing:
            print(f"PROMPTS: MISSING workload={wid} (required for a real run)")
        for line in prompt_problems:
            print(f"PROMPTS: FAIL {line}")
        serving_json["preflight"] = "SKIP(dry-run)"

    (out / "serving.json").write_text(json.dumps(serving_json, indent=2))
    run_meta = run_metadata(args.plan, out, plan)
    serve_json, bench_json = write_params(plan, out, cells, prompts, serving)

    for line in serving_lines(serving):
        print(line)
    for line in aa_map_lines(plan, serving):
        print(line)
    for line in not_aa_lines(skipped):
        print(line)
    print(
        f"PLAN: workloads={len(plan['aa']['workloads'])} "
        f"runnable={len(plan['aa']['workloads']) - len(skipped)} "
        f"concurrency={plan['aa']['concurrency']} "
        f"headline_concurrency={headline_concurrency(plan)} "
        f"cells={len(cells)} "
        f"runs={plan.get('runs', 1)} extras={len(plan['extra'])} "
        f"budget_min={plan['budget_min']} config={serving['config']}"
    )

    _install_signal_handlers()
    notifier = start_notify(out, plan, args.notify)
    if notifier is not None:
        atexit.register(stop_notify, notifier)
    started_run = True
    started = time.monotonic()

    try:
        sweep_failed = False
        signal_recorded = False
        if not args.skip_sweep:
            sweep_timeout_s = max(60.0, float(plan["budget_min"]) * 60.0)
            cell_timeout_s = float(plan.get("cell_timeout_min", 45)) * 60.0
            code, timeout_reason, signum = run_sweep(
                sweep_command(plan, out, serving, serve_json, bench_json),
                out / "sweep.log",
                serving["env"],
                timeout_s=sweep_timeout_s,
                cell_timeout_s=cell_timeout_s,
                cells=cells,
                dry_run=args.dry_run,
            )
            if args.dry_run:
                print(f"SWEEP-RUN: SKIP(dry-run) log={out / 'sweep.log'}")
            elif signum is not None:
                sweep_failed = True
                signal_recorded = True
                failures.append(f"SWEEP FAIL signal {signum}")
                print(f"SWEEP-RUN: FAIL SIGNAL {signum} log={out / 'sweep.log'}")
            elif timeout_reason:
                sweep_failed = True
                failures.append(f"SWEEP TIMEOUT {timeout_reason}")
                print(f"SWEEP-RUN: FAIL TIMEOUT {timeout_reason}")
            elif code != 0:
                sweep_failed = True
                failures.append(f"SWEEP FAIL rc={code}")
                print(f"SWEEP-RUN: FAIL rc={code} log={out / 'sweep.log'}")
            else:
                print(f"SWEEP-RUN: PASS log={out / 'sweep.log'}")

        results: dict[str, dict] = {}
        failed: dict[str, str] = {}
        if not args.dry_run:
            results, failed = collect_results(out, plan, cells)

        if args.dry_run:
            print(f"AA-CELL: SKIP(dry-run) cells={len(cells)} (no results expected)")
        else:
            lines, aa_failures = aa_lines(cell_map, results, plan, serving, failed)
            for line in lines:
                print(line)
            if aa_failures:
                failures.append(f"{aa_failures} cells FAIL/NOT-AA")
            for line in throughput_lines(cell_map, results, serving["config"]):
                print(line)
            for line in summary_rows(cell_map, results):
                print(line)
            written = write_cell_records(
                out, cell_map, results, plan, serving, run_meta
            )
            print(
                f"CELLS: wrote={len(written)} dir={out / 'cells'} "
                f"manifest={out / 'sweep-manifest.json'}"
            )

        if not args.skip_extra and sweep_failed:
            print(f"EXTRA: SKIP all {len(plan['extra'])} steps (sweep failed)")
        elif not args.skip_extra:
            for step in plan["extra"]:
                spent = (time.monotonic() - started) / 60
                if spent > plan["budget_min"]:
                    print(
                        f"BUDGET: STOP after {spent:.0f}min, "
                        f"step={step['name']} not run"
                    )
                    failures.append(f"BUDGET STOP at {step['name']}")
                    break
                if _SIGNAL is not None:
                    break
                if step.get("needs_server"):
                    label = "optional" if step.get("optional") else "required"
                    print(
                        f"EXTRA: step={step['name']} NOT-RUN {label} "
                        "needs :8000 after the sweep server exited and no "
                        "server_cmd is configured"
                    )
                    if not step.get("optional"):
                        failures.append(f"EXTRA NOT-RUN {step['name']}")
                    continue
                code, timed_out = run_extra(
                    step,
                    out,
                    serving["env"],
                    args.dry_run,
                    float(plan.get("extra_timeout_min", 60)),
                )
                if args.dry_run:
                    print(
                        f"EXTRA: step={step['name']} SKIP(dry-run) "
                        f"log=extra-{step['name']}.log"
                    )
                    continue
                if timed_out:
                    failures.append(f"EXTRA TIMEOUT {step['name']}")
                    print(f"EXTRA: step={step['name']} FAIL TIMEOUT")
                    continue
                if code != 0:
                    failures.append(f"EXTRA FAIL {step['name']} rc={code}")
                    print(
                        f"EXTRA: step={step['name']} FAIL rc={code} "
                        f"log=extra-{step['name']}.log"
                    )
                    continue
                problem = expectation_problem(step, out)
                if problem is not None:
                    failures.append(f"EXTRA FAIL {step['name']}: {problem}")
                    print(f"EXTRA: step={step['name']} FAIL {problem}")
                    continue
                print(f"EXTRA: step={step['name']} PASS log=extra-{step['name']}.log")

        if _SIGNAL is not None and not signal_recorded:
            failures.append(f"SIGNAL {_SIGNAL}")
    except BaseException as exc:  # a crash must still clean up and exit nonzero
        failures.append(f"EXCEPTION {type(exc).__name__}: {exc}")
        print(f"PLAN: FAIL {type(exc).__name__}: {exc}")
    finally:
        _kill_group(_ACTIVE_CHILD)
        stop_notify(notifier)
        if (
            started_run
            and plan.get("self_destruct")
            and not args.dry_run
            and not self_destruct()
        ):
            failures.append("SELF-DESTRUCT FAIL")

    print(f"PLAN-DONE: elapsed_min={(time.monotonic() - started) / 60:.1f}")
    if _SIGNAL is not None:
        if not failures:
            failures.append(f"SIGNAL {_SIGNAL}")
        print("PLAN-FAIL: " + " | ".join(failures))
        return 128 + int(_SIGNAL)
    if failures:
        print("PLAN-FAIL: " + " | ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
