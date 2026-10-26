"""Run log: one JSONL record per event, four record types, a machine-checked schema.

Prose: docs/log-schema.md. Schema: run_log.schema.json next to this file. A run is a directory
`lab/runs/<engine>-<UTC stamp>-<sha7>/` holding `run.jsonl`; once a file passes `max_bytes` the writer continues
in `run.1.jsonl`, `run.2.jsonl`, ... and the reader concatenates them in that order. Every record carries `type`
and `time` (ISO 8601 UTC). A value that was not measured is `null`, never a guess; readers print it as
`pending device`.

    python -m superinfer.logs.run_log collect DIR --engine mpk --model M [--lab LAB_RUN] [--server-log LOG] ...
    python -m superinfer.logs.run_log show DIR

`collect` writes DIR/run.jsonl from what a node step left behind: the `lab/run.py` run directory (copied into DIR
next to run.jsonl), the server's `--log-format json` log (`mpk_runtime_bound`, `mpk_step`, `mpk_kernels`), and
`python -m superinfer.kernels.probe --json` output. Without `--lab` it writes a run record and an all-null summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from superinfer.mpk.builders.engram_subset import subset_line, table_bytes_per_rank

PENDING = "pending device"
SCHEMA_PATH = Path(__file__).with_name("run_log.schema.json")
TYPES = ("run", "step", "kernel", "summary")
# The five numbers of a run, in print order.
SUMMARY_FIELDS = ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "tok_s", "peak_hbm_bytes")
LOG_NAME = "run.jsonl"
DEFAULT_MAX_BYTES = 64 << 20
LAB_FILES = ("summary.json", "records.jsonl", "config.yaml")
# Client step records use the lab measurement index; the server's own request ids stay as the server wrote them.
CLIENT_REQUEST = re.compile(r"^m\d+$")


class SchemaError(ValueError):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


def _time(t: datetime) -> str:
    return t.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


@cache
def _validator():
    from jsonschema import Draft202012Validator

    return Draft202012Validator(json.loads(SCHEMA_PATH.read_text()))


def _runtime_names() -> tuple[str, ...]:
    """The run record's runtime enum, read from the schema so the names live in one place."""
    schema = json.loads(SCHEMA_PATH.read_text())
    enum = schema["$defs"]["run"]["properties"]["runtime"]["enum"]
    return tuple(name for name in enum if name is not None)


def check(record: dict[str, Any]) -> dict[str, Any]:
    """The record if run_log.schema.json accepts it, else SchemaError naming the first problem."""
    kind = record.get("type")
    if kind not in TYPES:
        raise SchemaError(f"unknown record type {kind!r}; types are {', '.join(TYPES)}")
    errors = sorted(_validator().iter_errors(record), key=lambda e: (len(e.absolute_path), e.message))
    if errors:
        where = "/".join(str(p) for p in errors[0].absolute_path)
        raise SchemaError(f"{kind} record{' at /' + where if where else ''}: {errors[0].message}")
    if kind == "run" and record.get("excluded_engram_layers") and record["subset"] != subset_line(record["excluded_engram_layers"]):
        raise SchemaError("run record: subset does not name excluded_engram_layers")
    return record


def run_dir_for(root: Path, engine: str, sha: str | None, now: datetime | None = None) -> Path:
    """`<root>/<engine>-<UTC stamp>-<sha7>`, with `.2`, `.3`, ... on a clash. Not created."""
    base = Path(root) / f"{engine}-{(now or _now()).strftime('%Y%m%dT%H%M%SZ')}-{(sha or 'nogit')[:7]}"
    path, n = base, 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}.{n}")
    return path


class RunLog:
    """Appends to `<dir>/run.jsonl` (created with the directory). `run(...)` should be the first record."""

    def __init__(self, directory: Path, *, max_bytes: int = DEFAULT_MAX_BYTES, clock: Callable[[], datetime] = _now) -> None:
        self.dir, self.max_bytes, self.clock = Path(directory), max_bytes, clock
        self.dir.mkdir(parents=True, exist_ok=True)
        self._index, self._file = max(len(log_files(self.dir)) - 1, 0), None

    def _sink(self):
        if self._file is not None and self._file.tell() >= self.max_bytes:
            self._file.close()
            self._file, self._index = None, self._index + 1
        if self._file is None:
            self._file = (self.dir / _log_name(self._index)).open("a")
        return self._file

    def write(self, kind: str, **fields: Any) -> dict[str, Any]:
        record = check({"type": kind, "time": _time(self.clock()), **fields})
        sink = self._sink()
        sink.write(json.dumps(record, sort_keys=True) + "\n")
        sink.flush()
        return record

    def run(self, *, model: dict[str, Any], commit: dict[str, Any], engine: str, runtime: str | None,
            load: dict[str, Any], device: dict[str, Any] | str, start: str | None = None,
            excluded_engram_layers: Sequence[int] = (),
            excluded_engram_table_bytes_per_rank: Sequence[int] | None = None) -> dict[str, Any]:
        subset = ({"excluded_engram_layers": list(excluded_engram_layers), "subset": subset_line(excluded_engram_layers)}
                  if excluded_engram_layers else {})
        if excluded_engram_table_bytes_per_rank is not None:
            subset["excluded_engram_table_bytes_per_rank"] = list(excluded_engram_table_bytes_per_rank)
        return self.write("run", model=model, commit=commit, engine=engine, runtime=runtime, load=load, device=device,
                          start=start or _time(self.clock()), **subset)

    def step(self, *, request_id: str, step: int, token_id: int | None, latency_us: float | None,
             hbm_bytes: float | None) -> dict[str, Any]:
        return self.write("step", request_id=request_id, step=step, token_id=token_id, latency_us=latency_us,
                          hbm_bytes=hbm_bytes)

    def kernel(self, *, role: str | None, op: str | None, kernel: str | None, launches: int | None,
               total_us: float | None) -> dict[str, Any]:
        return self.write("kernel", role=role, op=op, kernel=kernel, launches=launches, total_us=total_us)

    def summary(self, *, ttft_ms: float | None, itl_p50_ms: float | None, itl_p95_ms: float | None, tok_s: float | None,
                peak_hbm_bytes: float | None) -> dict[str, Any]:
        return self.write("summary", ttft_ms=ttft_ms, itl_p50_ms=itl_p50_ms, itl_p95_ms=itl_p95_ms, tok_s=tok_s,
                          peak_hbm_bytes=peak_hbm_bytes)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> RunLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _log_name(index: int) -> str:
    return LOG_NAME if index == 0 else f"run.{index}.jsonl"


def log_files(directory: Path) -> list[Path]:
    files, index = [], 0
    while (path := Path(directory) / _log_name(index)).is_file():
        files.append(path)
        index += 1
    return files


def read_run(path: Path) -> dict[str, Any]:
    """{"dir", "run", "steps", "kernels", "summary"} of a run directory; SchemaError if it is not one."""
    path = Path(path)
    files = log_files(path)
    if not files:
        raise SchemaError(f"{path}: not a run log directory (no {LOG_NAME})")
    records = []
    for file in files:
        for n, line in enumerate(file.read_text().splitlines(), 1):
            if line.strip():
                try:
                    records.append(check(json.loads(line)))
                except (json.JSONDecodeError, SchemaError) as exc:
                    raise SchemaError(f"{file}:{n}: {exc}") from exc
    runs = [r for r in records if r["type"] == "run"]
    if len(runs) != 1:
        raise SchemaError(f"{path}: {len(runs)} run records, need exactly 1")
    summaries = [r for r in records if r["type"] == "summary"]
    return {"dir": str(path), "run": runs[0], "steps": [r for r in records if r["type"] == "step"],
            "kernels": [r for r in records if r["type"] == "kernel"], "summary": summaries[-1] if summaries else None}


def client_tokens(steps: Iterable[dict[str, Any]]) -> dict[str, list[int | None]]:
    """Client request id -> token ids in step order, requests in first-seen order (server steps left out)."""
    out: dict[str, list[tuple[int, int | None]]] = {}
    for s in steps:
        if CLIENT_REQUEST.match(s["request_id"]):
            out.setdefault(s["request_id"], []).append((s["step"], s["token_id"]))
    return {rid: [t for _, t in sorted(pairs, key=lambda p: p[0])] for rid, pairs in out.items()}


def pending(run: dict[str, Any]) -> bool:
    """True when a run's numbers are not device measurements: no GPU (the CPU adapter, or a step that never ran)."""
    return run["device"] == "cpu"


# --- collection from what a node step leaves behind -------------------------------------------------------------

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_state(root: Path | None = None) -> dict[str, Any]:
    root = root or Path(__file__).resolve().parents[2]
    try:
        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30).stdout

        return {"sha": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain").strip())}
    except (OSError, subprocess.SubprocessError):
        return {"sha": None, "dirty": None}


def device_facts(count: int) -> dict[str, Any] | str:
    """{name, cc, count} of the first visible NVIDIA GPU, or "cpu" when there is none."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return "cpu"
    first = next((line for line in out.splitlines() if line.strip()), None)
    if first is None:
        return "cpu"
    name, _, cc = (part.strip() for part in first.partition(","))
    return {"name": name, "cc": cc, "count": count}


def _axis(values: Sequence[int] | None) -> int | list[int] | None:
    if values is None:
        return None
    return values[0] if len(values) == 1 else list(values)


def load_facts(load: dict[str, Any] | None) -> dict[str, Any]:
    """The run record's `load` from a lab load object (lab/run.py `_load`). `config_sha256` hashes that object:
    the load-relevant part of the config, equal for s3_serve.yaml and s3_mpk.yaml."""
    if load is None:
        return dict.fromkeys(("config_sha256", "batch", "input_len", "output_len", "repetitions", "seed"))
    sweep = load.get("sweep", {})
    return {"config_sha256": _sha256(json.dumps(load, sort_keys=True).encode()), "batch": _axis(sweep.get("batch_sizes")),
            "input_len": _axis(sweep.get("input_lengths")), "output_len": _axis(sweep.get("output_lengths")),
            "repetitions": load.get("repetitions"), "seed": _axis(load.get("seeds"))}


def lab_load(config: Path) -> dict[str, Any]:
    """The lab load object of a config, without running it (imports lab from the checkout)."""
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from lab.config import load
    from lab.run import _load

    return _load(load(config))


def model_facts(model_dir: Path | None, revision: str | None) -> dict[str, Any]:
    config = Path(model_dir) / "config.json" if model_dir is not None else None
    return {"path": str(model_dir) if model_dir is not None else None, "revision": revision,
            "config_sha256": _sha256(config.read_bytes()) if config is not None and config.is_file() else None}


def server_events(log: Path | None) -> list[dict[str, Any]]:
    """The JSON objects of a `--log-format json` server log; other lines (tracebacks, text) are skipped."""
    if log is None or not Path(log).is_file():
        return []
    events = []
    for line in Path(log).read_text(errors="replace").splitlines():
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and "event" in event:
                events.append(event)
    return events


def probe_kernels(probe: Path | None) -> list[dict[str, Any]]:
    """Role rows of `python -m superinfer.kernels.probe --platform sm90 --json`, one per (role, kernel)."""
    if probe is None or not Path(probe).is_file():
        return []
    seen, out = set(), []
    for line in Path(probe).read_text().splitlines():
        row = json.loads(line) if line.startswith("{") else {}
        if "role" in row and (row["role"], row["kernel"]) not in seen:
            seen.add((row["role"], row["kernel"]))
            out.append({"role": row["role"], "op": None, "kernel": row["kernel"], "launches": None, "total_us": None})
    return out


def _client_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    """One step per generated token. Latency is TTFT for token 0 and the stream interval after it, only when the
    stream carried one token per event (else null: an interval would be split by guessing)."""
    detail = record.get("detail") or {}
    ids = detail.get("output_ids") or [None] * (detail.get("output_tokens") or 0)  # ref: ids unknown, count known
    intervals = detail.get("intervals_ms")
    timed = intervals is not None and record.get("ttft_ms") is not None and len(intervals) == len(ids) - 1
    latencies = [record["ttft_ms"], *intervals] if timed else [None] * len(ids)
    return [{"request_id": f"m{record['index']}", "step": i, "token_id": token,
             "latency_us": None if ms is None else ms * 1e3, "hbm_bytes": None}
            for i, (token, ms) in enumerate(zip(ids, latencies, strict=True))]


def collect(directory: Path, *, engine: str, runtime: str | None, model_dir: Path | None, gpus: int,
            lab_dir: Path | None = None, server_log: Path | None = None, probe: Path | None = None,
            config: Path | None = None, revision: str | None = None, not_run: bool = False,
            excluded_engram_layers: Sequence[int] = ()) -> Path:
    """Write `<directory>/run.jsonl` (and copy the lab run's files next to it); returns the directory.
    `not_run`: the row's step did not reach a device, so `device` is "cpu" whatever this host has."""
    directory = Path(directory)
    summary, records = None, []
    if lab_dir is not None:
        summary = json.loads((Path(lab_dir) / "summary.json").read_text())
        records = [json.loads(line) for line in (Path(lab_dir) / "records.jsonl").read_text().splitlines() if line.strip()]
        if summary.get("synthetic"):
            raise SchemaError(f"{lab_dir} is a synthetic lab run (lab/run.py --dry-run); its numbers are not measurements")
    events = server_events(server_log)
    bound = next((e for e in reversed(events) if e["event"] == "mpk_runtime_bound"), None)
    if bound is not None:
        runtime = bound.get("runtime", runtime)
        excluded_engram_layers = bound.get("excluded_engram_layers", excluded_engram_layers)
    excluded_table_bytes = None
    if excluded_engram_layers and model_dir is not None:
        excluded_table_bytes = table_bytes_per_rank(json.loads((Path(model_dir) / "config.json").read_text()),
                                                  excluded_engram_layers, gpus)
    load = summary.get("load") if summary else (lab_load(config) if config is not None else None)
    if engine == "ref":  # §10 I-4: the external server's version string; its tree is not ours to call dirty
        commit = {"sha": ((summary or {}).get("device") or {}).get("server_version") or "unknown", "dirty": None}
    else:
        commit = {"sha": summary["git_sha"], "dirty": summary["git_dirty"]} if summary else git_state()
    revision = revision or (summary or {}).get("model_revision")
    if revision is None and config is not None:
        import yaml

        revision = (yaml.safe_load(Path(config).read_text()).get("model") or {}).get("revision")
    device = "cpu" if runtime == "cpu" or not_run else device_facts(gpus)
    with RunLog(directory) as log:
        log.run(model=model_facts(model_dir, revision), commit=commit, engine=engine, runtime=runtime,
                load=load_facts(load), device=device, start=_lab_time(summary), excluded_engram_layers=excluded_engram_layers,
                excluded_engram_table_bytes_per_rank=excluded_table_bytes)
        for record in records:
            if record.get("status") == "ok":
                for step in _client_steps(record):
                    log.step(**step)
        for event in (e for e in events if e["event"] == "mpk_step"):
            for rid, token, position in zip(event["request_ids"], event["token_ids"], event["positions"], strict=True):
                log.step(request_id=str(rid), step=int(position), token_id=token, latency_us=event.get("latency_us"),
                         hbm_bytes=event.get("peak_hbm_bytes"))
        last_kernels = next((e["kernels"] for e in reversed(events) if e["event"] == "mpk_kernels"), None)
        for k in last_kernels or probe_kernels(probe):
            log.kernel(role=k.get("role"), op=k.get("op"), kernel=k.get("kernel"), launches=k.get("launches"),
                       total_us=k.get("total_us"))
        values = {e["metric"]: e.get("value") for e in (summary or {}).get("evaluations", [])}
        log.summary(ttft_ms=values.get("ttft_ms"), itl_p50_ms=values.get("itl_p50_ms"),
                    itl_p95_ms=values.get("itl_p95_ms"), tok_s=values.get("accepted_tok_s"),
                    peak_hbm_bytes=values.get("peak_hbm_bytes"))
    for name in LAB_FILES if lab_dir is not None else ():
        if (Path(lab_dir) / name).is_file() and Path(lab_dir).resolve() != directory.resolve():
            shutil.copyfile(Path(lab_dir) / name, directory / name)
    if excluded_engram_layers:
        summary = summary or {}
        summary.update(excluded_engram_layers=list(excluded_engram_layers), subset=subset_line(excluded_engram_layers))
        if excluded_table_bytes is not None:
            summary["excluded_engram_table_bytes_per_rank"] = excluded_table_bytes
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return directory


def _lab_time(summary: dict[str, Any] | None) -> str | None:
    started = (summary or {}).get("started_utc")
    return _time(datetime.fromisoformat(started)) if started else None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m superinfer.logs.run_log", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="write DIR/run.jsonl from a node step's outputs")
    c.add_argument("dir", type=Path)
    c.add_argument("--engine", required=True, choices=("deepinfer", "mpk", "ref"))
    c.add_argument("--runtime", choices=_runtime_names(),
                   help="overridden by the server log's mpk_runtime_bound event")
    c.add_argument("--model", type=Path, help="checkpoint directory (its config.json is hashed)")
    c.add_argument("--revision", help="model revision (default: the lab run's, else the config's)")
    c.add_argument("--gpus", type=int, default=1, help="device count the row uses")
    c.add_argument("--lab", type=Path, help="lab/run.py run directory (summary.json, records.jsonl)")
    c.add_argument("--server-log", type=Path, help="the server's --log-format json log")
    c.add_argument("--probe", type=Path, help="python -m superinfer.kernels.probe --json output")
    c.add_argument("--config", type=Path, help="lab config for load and revision when there is no lab run")
    c.add_argument("--not-run", action="store_true", help="the step did not reach a device: device is cpu")
    c.add_argument("--excluded-engram-layers", type=int, nargs="+", default=(), help="explicitly omitted lookup layers")
    show = sub.add_parser("show", help="validate a run directory and print its run and summary records")
    show.add_argument("dir", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "collect":
            print(collect(args.dir, engine=args.engine, runtime=args.runtime, model_dir=args.model, gpus=args.gpus,
                          lab_dir=args.lab, server_log=args.server_log, probe=args.probe, config=args.config,
                          revision=args.revision, not_run=args.not_run, excluded_engram_layers=args.excluded_engram_layers))
        else:
            run = read_run(args.dir)
            print(json.dumps({"run": run["run"], "summary": run["summary"], "steps": len(run["steps"]),
                              "kernels": len(run["kernels"])}, indent=2, sort_keys=True))
    except (SchemaError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"run_log: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
