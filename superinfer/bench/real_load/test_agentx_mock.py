# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise real agentx CLI on the frozen list against a CPU fixture API.

Generated responses/counters are fixtures, never model-performance measurements.
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--client", type=Path, required=True)
p.add_argument("--collector", type=Path, required=True)
p.add_argument("--tokenizer", type=Path, required=True)
p.add_argument("--smoke", action="store_true")
p.add_argument("--arm", default="A")
p.add_argument(
    "--data-dir",
    type=Path,
    default=Path(__file__).resolve().parents[2] / "reports/data/real-load",
)
a = p.parse_args()
kit = Path(__file__).resolve().parent
manifest = json.loads((a.data_dir / "manifest.json").read_text())
with gzip.open(a.data_dir / "histories.json.gz", "rt") as f:
    histories = json.load(f)
expected = manifest["requests"][:2] if a.smoke else manifest["requests"]
root = Path(tempfile.mkdtemp(prefix="real-agentx-mock-"))
model = root / "314113f8a7dadb388215396ba5fbee2c610a04d6"
model.mkdir()
shutil.copyfile(a.tokenizer, model / "tokenizer.json")
spec = importlib.util.spec_from_file_location("reporter", kit / "real_load.py")
reporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reporter)


def message_hash(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


hashes = {
    message_hash(histories[r["traj_id"]][: r["message_index"]]): r for r in expected
}
assert len(hashes) == len(expected)
state = {"index": 0, "counters": {name: 0 for name in reporter.COUNTERS}}
received = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.do_POST()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        data = json.loads(raw) if raw else None
        if self.path == "/v1/models":
            self.send_json(
                {
                    "object": "list",
                    "data": [
                        {"id": str(model), "object": "model", "owned_by": "fixture"}
                    ],
                }
            )
        elif self.path == "/metrics":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                "\n".join(
                    f"{name} {state['counters'][key]}"
                    for key, name in reporter.COUNTERS.items()
                ).encode()
            )
        elif self.path == "/tokenize":
            r = hashes[message_hash(data["messages"])]
            self.send_json({"count": r["isl"]})
        elif self.path == "/v1/completions":
            self.update(32)
            self.send_json(
                {
                    "id": "fixture-smoke",
                    "object": "text_completion",
                    "choices": [
                        {"text": "fixture", "finish_reason": "length", "index": 0}
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 32,
                        "total_tokens": 42,
                    },
                }
            )
        elif self.path == "/v1/chat/completions":
            r = expected[state["index"]]
            assert message_hash(data["messages"]) == message_hash(
                histories[r["traj_id"]][: r["message_index"]]
            )
            assert data["max_tokens"] == r["max_tokens"]
            assert data["ignore_eos"] and data["n"] == 1
            assert data["stream_options"]["include_usage"]
            assert "temperature" not in data and "top_p" not in data
            state["index"] += 1
            received.append([r["key"], r["isl"], r["max_tokens"]])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {
                "id": f"fixture-{state['index']}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": str(model),
            }
            self.event(
                {
                    **chunk,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "fixture"},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            time.sleep(0.003)
            self.event(
                {
                    **chunk,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": " output"},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            time.sleep(0.003)
            self.update(r["max_tokens"])
            self.event(
                {
                    **chunk,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                }
            )
            self.event(
                {
                    **chunk,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": r["isl"],
                        "completion_tokens": r["max_tokens"],
                        "total_tokens": r["isl"] + r["max_tokens"],
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            self.send_error(404)

    def send_json(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def event(self, body):
        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
        self.wfile.flush()

    def update(self, tokens):
        c = state["counters"]
        drafts = math.ceil(tokens / 3)
        c["drafts"] += drafts
        c["accepted"] += drafts * 2
        c["generation"] += tokens
        c["requests"] += 1
        c["decode_requests"] += 1
        c["decode_seconds"] += 0.006


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
out = root / a.arm
out.mkdir()
(out / "serve.log").write_text(
    "non-default args: "
    + repr(
        {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "standard",
            "enable_adaptive_verification": False,
            "tensor_parallel_size": 4,
        }
    )
)
env = dict(os.environ, AX=str(a.client), REAL_LOAD_DATA_DIR=str(a.data_dir))
print(root, flush=True)
try:
    with (out / "benchmark.log").open("w") as log:
        command = [
            "bash",
            str(kit / "run-real-load.sh"),
            str(out),
            f"http://127.0.0.1:{server.server_port}",
        ]
        if a.smoke:
            command.append("--smoke")
        result = subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1500
        )
    assert result.returncode == 0, (
        f"runner rc={result.returncode}; {out / 'benchmark.log'}"
    )
    effective = out / "real-smoke" if a.smoke else out
    summary_path = effective / "real-load-summary.json"
    summary = json.loads(summary_path.read_text())
    summary["measurement"] = "MOCK API FIXTURE; not model performance"
    summary_path.write_text(json.dumps(summary))
    (effective / "MOCK_ONLY.txt").write_text(
        "Real frozen inputs/client; synthetic CPU replies/counters. "
        "No model performance or acceptance measurement.\n"
    )
    with (out / "serve.log").open("a") as log:
        log.write(
            "\nMOCK ONLY SpecDecoding metrics: "
            f"Accepted: {state['counters']['accepted']} tokens, "
            f"Drafted: {state['counters']['drafts'] * 5} tokens\n"
        )
    subprocess.run(
        [str(a.client / "bin/python"), "-I", str(a.collector), str(effective)],
        check=True,
    )
    keys = json.loads((effective / "request_keys.json").read_text())
    assert keys == [[r["key"], 0] for r in expected]
    assert received == [[r["key"], r["isl"], r["max_tokens"]] for r in expected]
    (root / "received.json").write_text(json.dumps(received))
    print(
        f"MOCK ONLY PASS: real CLI + collector; {len(keys)} exact ordered requests; "
        f"{effective}",
        flush=True,
    )
finally:
    server.shutdown()
    server.server_close()
