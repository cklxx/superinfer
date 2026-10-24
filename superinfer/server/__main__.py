"""`python -m superinfer.server [flags]`; `--help` lists every flag."""

from __future__ import annotations

import os

import uvicorn

from superinfer.server.app import create_app
from superinfer.server.args import build_parser, parse_args
from superinfer.server.launch import build_runtime
from superinfer.observability import configure_logging


def main() -> None:
    args = parse_args()
    # ServerArgs is frozen. Keep this CLI-only option in argparse's namespace
    # until LOG-CR1's dataclass extension is approved.
    log_format = build_parser().parse_args().log_format
    configure_logging(args.log_level, log_format)
    os.environ["SUPERINFER_LOG_LEVEL"] = args.log_level
    os.environ["SUPERINFER_LOG_FORMAT"] = log_format
    runtime = build_runtime(args)
    app = create_app(runtime.engine, runtime.tokenizer, runtime.spec)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
