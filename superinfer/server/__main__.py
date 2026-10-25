"""`python -m superinfer.server [flags]`; `--help` lists every flag."""

from __future__ import annotations

import os
import sys

import uvicorn

from superinfer.server import dryrun
from superinfer.server.app import create_app
from superinfer.server.args import build_parser, parse_args
from superinfer.engine.mpk import _MPKUnavailable
from superinfer.server.launch import build_runtime
from superinfer.observability import configure_logging


def main() -> None:
    args = parse_args()
    # ServerArgs is frozen: --log-format, --dry-run and --platform are CLI-only and read from
    # argparse's namespace.
    parser = build_parser()
    ns = parser.parse_args()
    if ns.dry_run:
        if args.engine != "deepinfer":
            parser.error("--dry-run is only valid with --engine deepinfer")
        sys.exit(dryrun.run(args, ns.platform))
    configure_logging(args.log_level, ns.log_format)
    os.environ["SUPERINFER_LOG_LEVEL"] = args.log_level
    os.environ["SUPERINFER_LOG_FORMAT"] = ns.log_format
    try:
        runtime = build_runtime(args)
    except _MPKUnavailable as exc:
        sys.exit(f"superinfer: {exc}")
    app = create_app(runtime.engine, runtime.tokenizer, runtime.spec)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
