"""Gate the H200 session on the probe rows the real checkpoint actually needs.

    python scripts/probe_gate.py --model DIR [--platform sm90] [--ep 8] [--expert-dtype fp8] [--probe-jsonl FILE]

Resolves the V4.1 precision and kernel roles for (platform, checkpoint) exactly as the engine does,
then reads `python -m superinfer.kernels.probe` rows (from FILE, or by running the probe). Per role:
PASS when the first option whose precision conditions match has an `ok` probe (or is in-tree code);
WARN when it is not ok but a later matching option is usable (the run continues on the fallback);
FAIL when no matching option is usable. With --ep > 1, `deep_ep.EPBuffer` must be ok.
Ends with `PROBE-GATE: PASS|FAIL — <n> pass, <w> warn, <f> fail`; exit 0 only without FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_rows(path: str | None) -> dict[str, str]:
    if path is None:
        from superinfer.kernels.probe import probe

        return {row.kernel: row.status.value for row in probe() if row.model_family == "deepseek_v4_1"}
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["model_family"] == "deepseek_v4_1" and "role" not in row:  # role rows carry no status
                rows[row["kernel"]] = row["status"]
    return rows


def gate(
    model: Path,
    platform: str,
    ep: int,
    rows: dict[str, str],
    *,
    expert_dtype: str | None = None,
) -> tuple[list[str], int, int, int]:
    from dataclasses import fields

    from superinfer.models.ports.h200 import native_kernels, native_precision

    checkpoint = json.loads((model / "config.json").read_text())
    precision, _ = native_precision(platform, checkpoint, expert_dtype)
    precision_fields = {field.name for field in fields(precision)} | {"mma"}
    kernels = native_kernels(platform, precision)
    lines, passed, warned, failed = [], 0, 0, 0

    def usable(option) -> bool:
        return option.probe is None or rows.get(option.probe) == "ok"

    for role, _, options in kernels.roles:
        matching = [o for o in options
                    if all(getattr(precision, key) in values for key, values in o.when if key in precision_fields)]
        if not matching:
            lines.append(f"FAIL {role}: no option matches precision {precision}")
            failed += 1
            continue
        primary = matching[0]
        status = "in-tree" if primary.probe is None else rows.get(primary.probe, "missing")
        if usable(primary):
            lines.append(f"PASS {role}: {primary.kernel} ({status})")
            passed += 1
        elif fallback := next((o for o in matching[1:] if usable(o)), None):
            lines.append(f"WARN {role}: {primary.kernel} is {status}; running on fallback {fallback.kernel}")
            warned += 1
        else:
            lines.append(f"FAIL {role}: {primary.kernel} is {status} and no usable fallback")
            failed += 1
    if ep > 1:
        status = rows.get("deep_ep.EPBuffer", "missing")
        ok = status == "ok"
        lines.append(f"{'PASS' if ok else 'FAIL'} expert_parallel: deep_ep.EPBuffer ({status}) for --ep {ep}")
        passed, failed = passed + ok, failed + (not ok)
    return lines, passed, warned, failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--platform", default="sm90", choices=["sm90", "sm100"])
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--expert-dtype", choices=["bf16", "fp8"], help="explicit expert precision on platforms without FP4 MMA")
    parser.add_argument("--probe-jsonl")
    args = parser.parse_args(argv)
    lines, passed, warned, failed = gate(args.model, args.platform, args.ep, load_rows(args.probe_jsonl), expert_dtype=args.expert_dtype)
    print("\n".join(lines))
    print(f"PROBE-GATE: {'FAIL' if failed else 'PASS'} — {passed} pass, {warned} warn, {failed} fail")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
