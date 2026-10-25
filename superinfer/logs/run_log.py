"""Run log: one JSONL record per event, four events, a fixed schema (docs/log-schema.md).

A run is a directory `<root>/<engine>-<stamp>/` holding `events-0000.jsonl`, `events-0001.jsonl`, ... A file
rotates once it passes `max_bytes`; the reader concatenates them in name order. Every record carries `event`,
`ts` (UTC, ISO 8601, microseconds) and `seq` (0, 1, 2, ... across files). A measurement that was not taken is
`null`, never a guess; readers print it as `pending device`.

    python -m superinfer.logs.run_log new --engine mpk --model M --load '{...}' --out lab/runs
    python -m superinfer.logs.run_log from-lab <lab run dir> --model M --out lab/runs
    python -m superinfer.logs.run_log show <run dir>

`new` and `from-lab` print the run directory they created on stdout.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PENDING = "pending device"
# event -> the fields it carries besides event, ts and seq. A record with any other key, or without one of
# these, is refused by the writer and by the reader.
SCHEMA: dict[str, tuple[str, ...]] = {
    "run": ("model", "commit", "engine", "load", "device", "start_time"),
    "step": ("request_id", "step_index", "token_id", "latency_us", "hbm_bytes"),
    "kernel": ("role", "kernel", "launches", "total_us"),
    "summary": ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "tokens_per_s", "peak_hbm_bytes"),
}
COMMON = ("event", "ts", "seq")
# The five numbers of a run, in print order.
SUMMARY_FIELDS = SCHEMA["summary"]
FILE_PATTERN = "events-*.jsonl"
DEFAULT_MAX_BYTES = 64 << 20


class SchemaError(ValueError):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


def _stamp(t: datetime) -> str:
    return t.strftime("%Y%m%dT%H%M%S") + f"{t.microsecond // 1000:03d}Z"


def check(record: dict[str, Any]) -> dict[str, Any]:
    """The record if it matches SCHEMA exactly, else SchemaError naming the first problem."""
    event = record.get("event")
    if event not in SCHEMA:
        raise SchemaError(f"unknown event {event!r}; events are {', '.join(SCHEMA)}")
    if not isinstance(record.get("ts"), str) or not record["ts"]:
        raise SchemaError(f"{event} record has no timestamp")
    try:
        datetime.fromisoformat(record["ts"])
    except ValueError as exc:
        raise SchemaError(f"{event} record timestamp {record['ts']!r} is not ISO 8601") from exc
    expected = set(COMMON) | set(SCHEMA[event])
    if missing := sorted(expected - record.keys()):
        raise SchemaError(f"{event} record lacks {missing[0]!r}")
    if extra := sorted(record.keys() - expected):
        raise SchemaError(f"{event} record has unknown field {extra[0]!r}")
    return record


class RunLog:
    """Writer for one run. The directory is created on construction; `run(...)` should be the first record."""

    def __init__(self, root: Path, engine: str, *, max_bytes: int = DEFAULT_MAX_BYTES,
                 clock: Callable[[], datetime] = _now) -> None:
        self.clock, self.max_bytes, self.engine = clock, max_bytes, engine
        base = Path(root) / f"{engine}-{_stamp(clock())}"
        path, n = base, 1
        while path.exists():
            n += 1
            path = base.with_name(f"{base.name}.{n}")
        path.mkdir(parents=True)
        self.dir, self._seq, self._index, self._file = path, 0, 0, None

    def _sink(self):
        if self._file is not None and self._file.tell() >= self.max_bytes:
            self._file.close()
            self._file, self._index = None, self._index + 1
        if self._file is None:
            self._file = (self.dir / f"events-{self._index:04d}.jsonl").open("a")
        return self._file

    def write(self, event: str, **fields: Any) -> dict[str, Any]:
        record = check({"event": event, "ts": self.clock().isoformat(timespec="microseconds"), "seq": self._seq, **fields})
        sink = self._sink()
        sink.write(json.dumps(record, sort_keys=True) + "\n")
        sink.flush()
        self._seq += 1
        return record

    def run(self, *, model: str | None, commit: str | None, load: Any, device: Any,
            engine: str | None = None, start_time: str | None = None) -> dict[str, Any]:
        return self.write("run", model=model, commit=commit, engine=engine or self.engine, load=load, device=device,
                          start_time=start_time or self.clock().isoformat(timespec="microseconds"))

    def step(self, *, request_id: str, step_index: int, token_id: int | None, latency_us: float | None,
             hbm_bytes: int | None) -> dict[str, Any]:
        return self.write("step", request_id=request_id, step_index=step_index, token_id=token_id,
                          latency_us=latency_us, hbm_bytes=hbm_bytes)

    def kernel(self, *, role: str, kernel: str, launches: int | None, total_us: float | None) -> dict[str, Any]:
        return self.write("kernel", role=role, kernel=kernel, launches=launches, total_us=total_us)

    def summary(self, *, ttft_ms: float | None, itl_p50_ms: float | None, itl_p95_ms: float | None,
                tokens_per_s: float | None, peak_hbm_bytes: float | None) -> dict[str, Any]:
        return self.write("summary", ttft_ms=ttft_ms, itl_p50_ms=itl_p50_ms, itl_p95_ms=itl_p95_ms,
                          tokens_per_s=tokens_per_s, peak_hbm_bytes=peak_hbm_bytes)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> RunLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_run(path: Path) -> dict[str, Any]:
    """{"dir", "run", "steps", "kernels", "summary"} from a run directory; SchemaError if it is not one."""
    path = Path(path)
    files = sorted(path.glob(FILE_PATTERN))
    if not files:
        raise SchemaError(f"{path}: not a run log directory (no {FILE_PATTERN})")
    records = []
    for file in files:
        for n, line in enumerate(file.read_text().splitlines(), 1):
            if line.strip():
                try:
                    records.append(check(json.loads(line)))
                except (json.JSONDecodeError, SchemaError) as exc:
                    raise SchemaError(f"{file}:{n}: {exc}") from exc
    runs = [r for r in records if r["event"] == "run"]
    if len(runs) != 1:
        raise SchemaError(f"{path}: {len(runs)} run records, need exactly 1")
    summaries = [r for r in records if r["event"] == "summary"]
    return {"dir": str(path), "run": runs[0], "steps": [r for r in records if r["event"] == "step"],
            "kernels": [r for r in records if r["event"] == "kernel"], "summary": summaries[-1] if summaries else None}


def tokens_by_request(steps: Sequence[dict[str, Any]]) -> dict[str, list[int | None]]:
    """request id -> token ids in step order, requests in first-seen order."""
    out: dict[str, list[tuple[int, int | None]]] = {}
    for s in steps:
        out.setdefault(s["request_id"], []).append((s["step_index"], s["token_id"]))
    return {rid: [t for _, t in sorted(pairs, key=lambda p: p[0])] for rid, pairs in out.items()}


def git_head(root: Path | None = None) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root or Path(__file__).resolve().parents[2],
                              capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


# lab summary metric -> run log summary field (lab/configs/s3_*.yaml decision rules).
_LAB_METRICS = {"ttft_ms": "ttft_ms", "itl_p50_ms": "itl_p50_ms", "itl_p95_ms": "itl_p95_ms",
                "accepted_tok_s": "tokens_per_s", "peak_hbm_bytes": "peak_hbm_bytes"}


def from_lab(lab_dir: Path, out: Path, *, model: str | None, max_bytes: int = DEFAULT_MAX_BYTES) -> Path:
    """Convert a `lab/run.py` serve run (summary.json, records.jsonl) into a run log; returns its directory.

    Steps carry the generated token ids; `latency_us` and `hbm_bytes` stay null because the lab records only
    per-request aggregates. No kernel records: nothing on the serve path reports per-kernel launches yet.
    """
    lab_dir = Path(lab_dir)
    summary = json.loads((lab_dir / "summary.json").read_text())
    records = [json.loads(line) for line in (lab_dir / "records.jsonl").read_text().splitlines() if line.strip()]
    values = {e["metric"]: e.get("value") for e in summary.get("evaluations", [])}
    with RunLog(out, summary.get("engine") or "unknown", max_bytes=max_bytes) as log:
        log.run(model=model or summary.get("model_revision"), commit=summary.get("git_sha"), load=summary.get("load"),
                device=summary.get("device"), start_time=summary.get("started_utc"))
        for record in records:
            if record.get("status") != "ok":
                continue
            request_id = f"m{record['index']}"
            for i, token in enumerate((record.get("detail") or {}).get("output_ids") or []):
                log.step(request_id=request_id, step_index=i, token_id=token, latency_us=None, hbm_bytes=None)
        log.summary(**{field: values.get(metric) for metric, field in _LAB_METRICS.items()})
        return log.dir


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m superinfer.logs.run_log", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", help="a run with a run record and an all-null summary (nothing measured)")
    new.add_argument("--engine", required=True)
    new.add_argument("--model")
    new.add_argument("--commit", help="default: git HEAD of this checkout")
    new.add_argument("--load", default="null", help="JSON")
    new.add_argument("--device", default="null", help="JSON")
    new.add_argument("--out", type=Path, required=True)
    lab = sub.add_parser("from-lab", help="convert a lab/run.py serve run directory")
    lab.add_argument("lab_dir", type=Path)
    lab.add_argument("--model", help="default: the lab run's model revision")
    lab.add_argument("--out", type=Path, required=True)
    show = sub.add_parser("show", help="validate a run directory and print its run and summary records")
    show.add_argument("run_dir", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "new":
            with RunLog(args.out, args.engine) as log:
                log.run(model=args.model, commit=args.commit or git_head(), load=json.loads(args.load),
                        device=json.loads(args.device))
                log.summary(**dict.fromkeys(SUMMARY_FIELDS))
            print(log.dir)
        elif args.command == "from-lab":
            print(from_lab(args.lab_dir, args.out, model=args.model))
        else:
            run = read_run(args.run_dir)
            print(json.dumps({"run": run["run"], "summary": run["summary"], "steps": len(run["steps"]),
                              "kernels": len(run["kernels"])}, indent=2, sort_keys=True))
    except (SchemaError, OSError, json.JSONDecodeError) as exc:
        print(f"run_log: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
