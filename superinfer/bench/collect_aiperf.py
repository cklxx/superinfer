# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preserve agentx exports and ordered request keys beside benchmark.log.

Run with the client interpreter and -I; argument is the benchmark output directory.
The aggregate JSON alone cannot establish request pairing: keys come from JSONL.
"""

import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    artifacts = out / "aiperf_artifacts"
    summary = artifacts / "profile_export_aiperf.json"
    records = artifacts / "profile_export.jsonl"
    json.loads(summary.read_text())
    keys = []
    with records.open() as stream:
        for line in stream:
            row = json.loads(line)
            meta = row["metadata"]
            if meta["benchmark_phase"] == "profiling":
                keys.append(
                    (
                        meta["request_start_ns"],
                        meta["conversation_id"],
                        meta["turn_index"],
                    )
                )
    if not keys:
        raise SystemExit("AIPERF-EXPORT FAIL: no profiling request keys")
    outputs = [
        out / summary.name,
        out / records.name,
        out / "request_keys.json",
        out / "aiperf_exports.json",
    ]
    if any(path.exists() for path in outputs):
        raise SystemExit("AIPERF-EXPORT FAIL: refusing to overwrite collected exports")
    shutil.copyfile(summary, outputs[0])
    shutil.copyfile(records, outputs[1])
    outputs[2].write_text(json.dumps([key[1:] for key in sorted(keys)]) + "\n")
    outputs[3].write_text(
        json.dumps(
            {
                "summary_source": str(summary),
                "requests_source": str(records),
                "preserved": [path.name for path in outputs[:3]],
                "profiling_requests": len(keys),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"AIPERF-EXPORT PASS: {len(keys)} request keys; manifest={outputs[3]}")


if __name__ == "__main__":
    main()
