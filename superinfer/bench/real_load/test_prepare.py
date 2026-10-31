# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU API-contract smoke; no model is loaded and counts are a fixture."""

import gzip
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

kit = Path(__file__).resolve().parent
root = Path(tempfile.mkdtemp(prefix="real-load-prepare-check-"))
model = root / "314113f8a7dadb388215396ba5fbee2c610a04d6"
model.mkdir()
(model / "tokenizer.json").write_text("fixture tokenizer")
prepared_kit = root / "kit"
prepared_kit.mkdir()
# Separate fixture kit; never replace the selected real corpus.
(prepared_kit / "real_load.py").write_bytes((kit / "real_load.py").read_bytes())
(prepared_kit / "client-freeze.txt").write_text(
    "\n".join(
        f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
    )
)
messages = [
    {"role": "system", "content": "fixture"},
    {"role": "user", "content": "fixed"},
]
with gzip.open(prepared_kit / "histories.json.gz", "wt") as stream:
    json.dump({"trace": messages}, stream)
manifest = {
    "histories_sha256": hashlib.sha256(
        (prepared_kit / "histories.json.gz").read_bytes()
    ).hexdigest(),
    "tokenizer_sha256": hashlib.sha256(
        (model / "tokenizer.json").read_bytes()
    ).hexdigest(),
    "requests": [
        {
            "traj_id": "trace",
            "message_index": 2,
            "key": "trace-2",
            "isl": 20000,
            "max_tokens": 64,
        }
    ],
}
(prepared_kit / "manifest.json").write_text(json.dumps(manifest))
out = root / "out"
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
requests = []


class Server(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.do_POST()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        data = json.loads(raw) if raw else None
        requests.append((self.path, data))
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": str(model)}]}).encode()
        elif self.path == "/tokenize":
            assert data["messages"] == messages
            body = b'{"count": 20000}'
        elif self.path == "/metrics":
            names = [
                "spec_decode_num_drafts_total",
                "spec_decode_num_accepted_tokens_total",
                "generation_tokens_total",
                "request_success_total",
                "request_decode_time_seconds_sum",
                "request_decode_time_seconds_count",
                "num_preemptions_total",
            ]
            body = "\n".join(f"vllm:{name} 1" for name in names).encode()
        elif self.path == "/v1/completions":
            body = b'{"usage": {"completion_tokens":32}}'
        else:
            raise AssertionError(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)


server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
try:
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            str(prepared_kit / "real_load.py"),
            "prepare",
            str(out),
            f"http://127.0.0.1:{server.server_port}",
            "--data-dir",
            str(prepared_kit),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    (root / "cli.txt").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr
    payload = json.loads((out / "real-inputs.json").read_text())["data"][0]["payloads"][
        0
    ]
    assert payload["messages"] == messages
    assert "temperature" not in payload and "top_p" not in payload
    assert payload["ignore_eos"] is True and payload["stream_options"]["include_usage"]
    config = json.loads((out / "real-config.yaml").read_text())
    phase = config["benchmark"]["phases"]
    assert (
        phase["requests"] == 1 and phase["concurrency"] == 1 and "duration" not in phase
    )
    assert config["benchmark"]["dataset"]["sampling"] == "sequential"
    assert not (out / "request_keys.json").exists()
    print("prepare API contract PASS (fixture, not model validation)", root)
finally:
    server.shutdown()
    server.server_close()
