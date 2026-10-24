"""CLI: `python -m superinfer.bench serve ...` and `python -m superinfer.bench kernels {m1,m2,m3,m7} ...`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from superinfer.bench import kernels, serve


def _token_range(value: str) -> tuple[int, int]:
    lo, sep, hi = value.partition(":")
    if not sep:
        raise argparse.ArgumentTypeError("expected LO:HI")
    return int(lo), int(hi)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m superinfer.bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="O7 fixed load against a running server: TTFT, p50/p95 interval, decode tok/s")
    s.add_argument("--url", required=True, help="server base URL, e.g. http://127.0.0.1:30000")
    s.add_argument("--route", choices=("generate", "completions"), default="generate")
    s.add_argument("--input-len", type=int, default=2048)
    s.add_argument("--output-len", type=int, default=256)
    s.add_argument("--runs", type=int, default=5)
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--seed", type=int, default=0, help="prompt seed of the first request; each request adds its index")
    s.add_argument("--token-range", type=_token_range, default=serve.DEFAULT_TOKEN_RANGE, metavar="LO:HI",
                   help="prompt token ids are drawn from [LO, HI) (default %(default)s)")
    s.add_argument("--timeout", type=float, default=600.0, help="per-request HTTP timeout in seconds")
    s.add_argument("--out", type=Path, metavar="FILE.jsonl", help="also append the per-run JSON lines here")

    k = sub.add_parser("kernels", help="M1/M2/M3/M7 kernel harnesses with shapes from DIR/config.json")
    k.add_argument("step", choices=kernels.STEPS)
    k.add_argument("--model", required=True, type=Path, metavar="DIR", help="checkpoint directory containing config.json")
    k.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    k.add_argument("--allow-arch", action="store_true", help="run on a non-SM90 cuda device; results are labelled with its arch")
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--iters", type=int, default=3, help="timed iterations per case (median reported)")
    k.add_argument("--out", type=Path, metavar="FILE.jsonl", help="also append the JSON lines here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        return serve.bench(serve.ServeArgs(
            url=args.url.rstrip("/"), route=args.route, input_len=args.input_len, output_len=args.output_len,
            runs=args.runs, warmup=args.warmup, seed=args.seed, token_range=args.token_range,
            timeout_s=args.timeout, out=args.out,
        ))
    return kernels.bench(kernels.KernelArgs(
        step=args.step, model=args.model, device=args.device, allow_arch=args.allow_arch,
        seed=args.seed, iters=args.iters, out=args.out,
    ))


if __name__ == "__main__":
    sys.exit(main())
