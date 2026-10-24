"""`python -m superinfer.server [flags]`; `--help` lists every flag."""

from __future__ import annotations

import os
import sys


def main() -> None:
    from superinfer.server.args import build_parser, parse_args

    # --log-format, --dry-run and --platform are CLI-only: ServerArgs stays frozen, so read them
    # from argparse's namespace.
    parser = build_parser()
    ns = parser.parse_args()
    args = parse_args()
    if ns.dry_run:
        from superinfer.server import dryrun

        if args.engine != "deepinfer":
            parser.error("--dry-run is only valid with --engine deepinfer")
        sys.exit(dryrun.run(args, ns.platform))

    import uvicorn

    from superinfer.observability import configure_logging
    from superinfer.server.app import create_app
    from superinfer.server.launch import build_runtime

    configure_logging(args.log_level, ns.log_format)
    os.environ["SUPERINFER_LOG_LEVEL"] = args.log_level
    os.environ["SUPERINFER_LOG_FORMAT"] = ns.log_format
    runtime = build_runtime(args)
    app = create_app(runtime.engine, runtime.tokenizer, runtime.spec)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
