"""`python -m superinfer.server [flags]`; `--help` lists every flag."""

from __future__ import annotations

import uvicorn

from superinfer.server.app import create_app
from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime


def main() -> None:
    args = parse_args()
    runtime = build_runtime(args)
    app = create_app(runtime.engine, runtime.tokenizer, runtime.spec)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
