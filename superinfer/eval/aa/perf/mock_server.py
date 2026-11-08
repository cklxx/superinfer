# SPDX-License-Identifier: Apache-2.0
"""A deterministic CPU mock of an OpenAI-compatible streaming endpoint.

It exists so the perf harness can be tested without a GPU: the mock sleeps a fixed
TTFT and inter-token interval, streams a fixed number of chunks, and reports `usage`.
Tests assert the harness recovers those constants.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass
class MockConfig:
    ttft_s: float = 0.03
    itl_s: float = 0.005
    completion_tokens: int = 20
    prompt_tokens: int = 1000
    usage_tokens: int | None = None  # override the reported count for mismatch tests
    cached_tokens: int = 0
    cache_hit_fraction: float = 0.0  # share of prompt tokens reported as cache hits


def _handler(config: MockConfig) -> type[BaseHTTPRequestHandler]:
    state = {"hits": 0.0, "queries": 0.0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args) -> None:  # noqa: D102, ARG002
            return

        def _send(self, payload: dict) -> None:
            line = "data: " + json.dumps(payload) + "\n\n"
            self.wfile.write(line.encode())
            self.wfile.flush()

        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/metrics":
                self.send_error(404)
                return
            with lock:
                hits = state["hits"]
                queries = state["queries"]
            body = (
                "# HELP vllm:prefix_cache_queries Prefix cache queries.\n"
                "# TYPE vllm:prefix_cache_queries counter\n"
                'vllm:prefix_cache_queries_total{model_name="mock",engine="0"} '
                f"{queries:.0f}\n"
                "# HELP vllm:prefix_cache_hits Prefix cache hits.\n"
                "# TYPE vllm:prefix_cache_hits counter\n"
                'vllm:prefix_cache_hits_total{model_name="mock",engine="0"} '
                f"{hits:.0f}\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            with lock:
                state["queries"] += config.prompt_tokens
                state["hits"] += config.prompt_tokens * config.cache_hit_fraction
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            time.sleep(config.ttft_s)
            for index in range(config.completion_tokens):
                self._send(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": f"t{index}"},
                                "finish_reason": None,
                            }
                        ]
                    }
                )
                time.sleep(config.itl_s)
            reported = config.usage_tokens or config.completion_tokens
            self._send(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": config.prompt_tokens,
                        "completion_tokens": reported,
                        "total_tokens": config.prompt_tokens + reported,
                        "prompt_tokens_details": {
                            "cached_tokens": config.cached_tokens
                        },
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def start(config: MockConfig | None = None) -> tuple[ThreadingHTTPServer, str]:
    """Start the mock on an ephemeral localhost port; returns (server, base_url)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(config or MockConfig()))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"
