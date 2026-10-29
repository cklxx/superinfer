"""cmp.py THEIRS.json OURS.json: side-by-side of the aiperf metrics behind InferenceX's interactivity number."""
import json
import sys

KEYS = ("output_token_throughput_per_user", "inter_token_latency", "time_to_first_token",
        "output_token_throughput", "request_count", "benchmark_duration")
a, b = (json.load(open(p)) for p in sys.argv[1:3])
print(f"{'metric':38s} {'stat':5s} {'InferenceX':>12s} {'ours':>12s}")
for k in KEYS:
    for s in ("avg", "p50", "p90"):
        x, y = (a.get(k) or {}).get(s), (b.get(k) or {}).get(s)
        if x is not None or y is not None:
            print(f"{k:38s} {s:5s} {x if x is None else round(x, 3):>12} {y if y is None else round(y, 3):>12}")
