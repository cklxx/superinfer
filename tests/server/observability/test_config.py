import asyncio
import json
import sys

import httpx
import pytest

from superinfer.observability import LOGGER
from superinfer.server import __main__ as server
from superinfer.server.args import build_parser, parse_args


@pytest.mark.parametrize("options,expected", [
    ([], "text"), (["--log-format", "json"], "json"),
    (["--log-format", "json", "--log-level", "warning"], None),
])
def test_cli_configures_log_sink(monkeypatch, capsys, options, expected):
    # Exercise the executable's configuration while keeping network binding in the live report.
    def serve(app, **kwargs):
        async def run():
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://instance") as client:
                    response = await client.post("/generate", headers={"X-Request-Id": "cli"}, json={
                        "input_ids": [7], "sampling": {"max_new_tokens": 1},
                    })
                    assert response.status_code == 200
        asyncio.run(run())

    monkeypatch.setattr(server.uvicorn, "run", serve)
    monkeypatch.setattr(sys, "argv", ["superinfer.server", *options])
    monkeypatch.setattr(LOGGER, "handlers", [])
    monkeypatch.setattr(LOGGER, "level", LOGGER.level)
    monkeypatch.setattr(LOGGER, "propagate", LOGGER.propagate)
    # Restore the spawned-worker options that main sets as well.
    monkeypatch.setenv("SUPERINFER_LOG_LEVEL", "info")
    monkeypatch.setenv("SUPERINFER_LOG_FORMAT", "text")
    try:
        server.main()
        lines = capsys.readouterr().err.splitlines()
        if expected == "json":
            rows = [json.loads(line) for line in lines]
            assert [r["event"] for r in rows if r["request_id"] == "cli"] == ["accepted", "terminal"]
        elif expected == "text":
            assert any('event="terminal"' in line and 'request_id="cli"' in line for line in lines)
        else:
            assert lines == []
    finally:
        for handler in LOGGER.handlers:
            handler.close()


def test_log_options_preserve_frozen_args():
    assert build_parser().parse_args([]).log_format == "text"
    assert parse_args(["--log-format", "json"]).log_level == "info"
    assert "log_format" not in parse_args([]).__dataclass_fields__
